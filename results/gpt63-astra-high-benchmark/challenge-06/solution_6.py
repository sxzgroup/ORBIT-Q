"""Digital-analog VQE with TensorCircuit's global Schrödinger solver."""

import jax
import jax.numpy as jnp
import numpy as np
import optax
import tensorcircuit as tc


def _operators(n):
    """Build matrix-free Pauli sums with open boundaries."""
    def strings(pauli, width):
        return [
            [0] * i + [pauli] * width + [0] * (n - i - width)
            for i in range(n - width + 1)
        ]

    mvp = tc.quantum.PauliStringSum2MVP
    xy = mvp(strings(1, 2) + strings(2, 2), [1.] * (2 * (n - 1)))
    zz = mvp(strings(3, 2), [1.] * (n - 1))
    field = mvp(strings(3, 1), [(-1.) ** i for i in range(n)])

    def analog(_time, coupling, detuning):
        return lambda v: coupling * xy(v) + detuning * field(v)

    def target(v):
        return 0.7 * xy(v) + 1.1 * zz(v) + 0.25 * field(v)

    return analog, target


@tc.set_function_backend("jax")
@tc.set_function_dtype("complex128")
def run_solution(config):
    backend = tc.backend
    n, blocks = config["n_qubits"], config["n_blocks"]
    lo, hi = config["t_min"], config["t_max"]
    analog, target = _operators(n)
    solver = dict(
        ode_backend="jaxode",
        rtol=config["ode_rtol"],
        atol=config["ode_atol"],
        max_steps=config["ode_max_steps"],
    )

    initial = tc.Circuit(n)
    for k in range(1, n, 2):
        initial.x(k)
    neel = initial.state()

    def physical(raw):
        s, j, d = raw.T
        return lo + (hi - lo) * jax.nn.sigmoid(s), jnp.tanh(j), jnp.tanh(d)

    def block(state, inputs):
        duration, coupling, detuning, angles = inputs
        # Integrate the full Hamiltonian and pass both controls to the adjoint.
        evolved = tc.timeevol.ode_evol_global(
            analog, state, jnp.array([0., duration]), None, coupling, detuning, **solver
        )[-1]
        circuit = tc.Circuit(n, inputs=evolved)
        # The rightmost factor of RZ(alpha) RY(beta) RZ(gamma) acts first.
        for k in range(n):
            alpha, beta, gamma = angles[k]
            circuit.rz(k, theta=gamma)
            circuit.ry(k, theta=beta)
            circuit.rz(k, theta=alpha)
        return circuit.state()

    def loss(params):
        raw, angles = params
        state = backend.scan(block, (*physical(raw), angles), neel)
        # Normalize the expectation to account for numerical ODE norm drift.
        energy = tc.expectation(bra=state, ket=target(state))
        norm_sq = tc.expectation(ket=state)
        return backend.real(energy / norm_sq) / n

    adam = optax.adam(config["learning_rate"])
    value_grad = backend.value_and_grad(loss)

    def update(carry, _):
        params, moments = carry
        energy, grads = value_grad(params)
        delta, moments = adam.update(grads, moments, params)
        return (optax.apply_updates(params, delta), moments), energy

    angles = np.random.default_rng(0).normal(0., 0.1, (blocks, n, 3))
    params = (jnp.tile(jnp.array([0., 0.1, 0.1]), (blocks, 1)), jnp.asarray(angles))
    ((raw, _), _), history = jax.lax.scan(
        update, (params, adam.init(params)), None, length=config["max_steps"]
    )
    times, couplings, detunings = physical(raw)
    return {
        "final_analog_times": np.asarray(times),
        "final_analog_couplings": np.asarray(couplings),
        "final_analog_detunings": np.asarray(detunings),
        "energy_density_history": np.asarray(history),
    }
