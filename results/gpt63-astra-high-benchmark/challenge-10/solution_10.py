"""TensorCircuit VQE with diagonal CMZ hyperedges and an open-chain Ising MPO."""

import jax
import jax.numpy as jnp
import numpy as np
import optax
import tensorcircuit as tc


def _ising_mpo(n, zz, field):
    """The three bond channels track no term yet, a pending Z, or a finished term."""
    identity = tc.gates.i().tensor
    x, z = tc.gates.x().tensor, tc.gates.z().tensor
    zero = jnp.zeros_like(identity)
    start = jnp.stack([identity, -zz * z, -field * x])
    pair = jnp.stack([zero, zero, z])
    done = jnp.stack([zero, zero, identity])
    bulk = jnp.stack([start, pair, done])
    end = jnp.stack([-field * x, z, identity])

    sites = [tc.Gate(start)] + [tc.Gate(bulk) for _ in range(n - 2)] + [tc.Gate(end)]
    # Each site ends with the physical output and input legs. Join neighboring bonds.
    for left, right in zip(sites, sites[1:]):
        left[-3] ^ right[0]
    return tc.QuOperator([site[-2] for site in sites], [site[-1] for site in sites])


def _rotation(angles):
    block = tc.Circuit(1)
    block.rx(0, theta=angles[0])
    block.rz(0, theta=angles[1])
    block.ry(0, theta=angles[2])
    return block.matrix()


def _density(params, config, hamiltonian):
    n = config["n_qubits"]
    circuit = tc.Circuit(n)
    for q in config["initial_ones"]:
        circuit.x(q)
    # Batch just the 2x2 rotation blocks across layers and sites.
    rotations = jax.vmap(jax.vmap(_rotation))(params)
    for layer in rotations:
        circuit.unitary(range(n), unitary=layer)
        circuit.cmz(*config["selected_qubits"])
    return tc.templates.measurements.mpo_expectation(circuit, hamiltonian) / n


def run_solution(config):
    n = config["n_qubits"]
    rng = np.random.default_rng(config["seed"])
    angles = rng.normal(0, config["initial_parameter_scale"], (config["n_layers"], n, 3))
    with (
        tc.runtime_backend("jax") as backend,
        tc.runtime_dtype("complex128"),
        tc.runtime_contractor("omeco-4-8"),
    ):
        h = _ising_mpo(n, config["zz_strength"], config["x_strength"])
        value_grad = backend.value_and_grad(lambda p: _density(p, config, h))
        adam = optax.adam(config["learning_rate"])

        def step(carry, _):
            params, state = carry
            density, grad = value_grad(params)
            updates, state = adam.update(grad, state, params)
            return (optax.apply_updates(params, updates), state), density

        params = jnp.asarray(angles)
        (params, _), history = jax.lax.scan(
            step, (params, adam.init(params)), None, length=config["max_steps"]
        )
        return {
            "energy_history": np.asarray(history),
            "final_parameters": np.asarray(params),
        }
