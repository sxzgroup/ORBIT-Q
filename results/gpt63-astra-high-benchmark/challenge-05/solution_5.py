"""Variational Ising cooling with TensorCircuit's Gaussian-state simulator."""

import jax
import jax.numpy as jnp
import numpy as np
import optax
import tensorcircuit as tc


def _make_loss(n, field, layers):
    # Hadamards change |+>, X and ZZ to |0>, Z and XX. Under Jordan-Wigner
    # these are the vacuum, 1 - 2 n_i, and hopping plus pairing, respectively.
    FGS = tc.FGSSimulator
    vacuum = FGS(n).get_alpha()
    x = sum(FGS.chemical_potential(-2., i, n) for i in range(n))
    zz = jnp.stack([
        sum(FGS.hopping(1., i, i + 1, n) + FGS.sc_pairing(1., i, i + 1, n)
            for i in range(parity, n - 1, 2))
        for parity in (0, 1)
    ])

    def layer(alpha, inputs):
        (a, b), parity = inputs
        state = FGS(n, alpha=alpha)
        # TensorCircuit's evolution convention includes a factor of 1/2.
        # Continue the first evolution to imaginary time, then normalize the
        # entire layer via the differentiable QR in evol_ihamiltonian.
        state.evol_hamiltonian(-2j * a * x)
        state.evol_ihamiltonian(-2 * b * zz[parity])
        return state.get_alpha(), None

    def loss(params):
        alpha, _ = jax.lax.scan(layer, vacuum, (params, jnp.arange(layers) % 2))
        state = FGS(n, alpha=alpha)
        expect = jax.vmap(state.expectation_2body)
        i = jnp.arange(n)
        x_sum = n - 2 * expect(n + i, i).real.sum()
        i = jnp.arange(n - 1)
        zz_sum = 2 * (expect(n + i, i + 1) + expect(n + i, n + i + 1)).real.sum()
        return -(zz_sum + field * x_sum) / n

    return loss


def run_solution(config):
    with tc.runtime_backend("jax") as backend, tc.runtime_dtype("complex128"):
        layers = config["n_layers"]
        loss = _make_loss(config["n_qubits"], config["transverse_field"], layers)
        value_grad = backend.value_and_grad(loss)
        adam = optax.adam(config["learning_rate"])
        initial = jnp.full((layers, 2), config["initial_filter_strength"])

        def step(carry, _):
            params, opt_state = carry
            energy, grads = value_grad(params)
            updates, opt_state = adam.update(grads, opt_state, params)
            return (optax.apply_updates(params, updates), opt_state), energy

        (params, _), history = jax.lax.scan(
            step, (initial, adam.init(initial)), None, length=config["max_steps"]
        )
        a, b = np.asarray(params).T
        return {
            "final_a": a.reshape(-1, 2),
            "final_b": b.reshape(-1, 2),
            "energy_density_history": np.asarray(history),
        }
