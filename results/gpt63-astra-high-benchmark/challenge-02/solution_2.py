"""Entanglement-profile VQE using TensorCircuit and JAX."""

import jax
import jax.numpy as jnp
import numpy as np
import optax
import tensorcircuit as tc


def _hamiltonian(n, anisotropy, field):
    strings, weights = [], []
    for i in range(n - 1):
        for axis, weight in zip("xyz", (1.0, 1.0, anisotropy)):
            strings.append(tc.quantum.xyz2ps({axis: [i, i + 1]}, n))
            weights.append(weight)
    for i in range(n):
        strings.append(tc.quantum.xyz2ps({"z": [i]}, n))
        weights.append(field * (-1) ** i)

    # Combine duplicate sparse entries once before transferring to JAX.
    with tc.runtime_backend("numpy"):
        h = tc.quantum.PauliStringSum2COO(strings, weights, numpy=True)
    return tc.backend.coo_sparse_matrix_from_numpy(h)


def _pair(angles):
    """Fuse the two local rotations and the interaction on a single bond."""
    c = tc.Circuit(2)
    for i in range(2):
        c.ry(i, theta=angles[2 * i])
        c.rz(i, theta=angles[2 * i + 1])
    # On one bond XX, YY and ZZ commute. TC's rotations use half angles.
    c.rxx(0, 1, theta=2 * angles[4])
    c.ryy(0, 1, theta=2 * angles[5])
    c.rzz(0, 1, theta=2 * angles[6])
    return c.matrix()


def _block(state, angles, n, left):
    # Each bond is used once per block. The odd sublayer leaves both ends free.
    gates = jax.vmap(_pair)(angles[:-4].reshape(n - 1, 7))
    ends = angles[-4:].reshape(2, 2)
    c = tc.Circuit(n, inputs=state)
    for i in range(0, n - 1, 2):
        c.any(i, i + 1, unitary=gates[i])
    for j, i in enumerate((0, n - 1)):
        c.ry(i, theta=ends[j, 0])
        c.rz(i, theta=ends[j, 1])
    for i in range(1, n - 1, 2):
        c.any(i, i + 1, unitary=gates[i])
    state = c.state()
    rho = tc.quantum.reduced_density_matrix(state, subsystem_to_keep=left)
    return state, tc.quantum.renyi_entropy(rho, k=2)


def run_solution(config):
    with tc.runtime_backend("jax"), tc.runtime_contractor("plain"):
        return _train(config)


def _train(config):
    n = config["n_qubits"]
    left = list(range(config["subsystem_size"]))
    targets = jnp.asarray(config["target_entropies"])
    h = _hamiltonian(n, config["zz_anisotropy"], config["staggered_field"])
    initial = tc.Circuit(n)
    for i in range(1, n, 2):
        initial.x(i)
    start = initial.state()

    def objective(params):
        final, entropies = jax.lax.scan(
            lambda state, p: _block(state, p, n, left), start, params
        )
        circuit = tc.Circuit(n, inputs=final)
        energy = tc.templates.measurements.sparse_expectation(circuit, h) / n
        mse = jnp.mean(jnp.square(entropies - targets))
        loss = energy + config["entropy_weight"] * mse
        return loss, (energy, mse, entropies)

    evaluate = tc.backend.value_and_grad(objective, has_aux=True)
    adam = optax.adam(config["learning_rate"])

    def step(carry, _):
        params, opt_state = carry
        (loss, (energy, mse, entropies)), grads = evaluate(params)
        updates, opt_state = adam.update(grads, opt_state, params)
        return (optax.apply_updates(params, updates), opt_state), {
            "energy_density_history": energy,
            "loss_history": loss,
            "entropy_mse_history": mse,
            "entropy_history": entropies,
        }

    shape = (config["n_layers"] // 2, 7 * (n - 1) + 4)
    params = jnp.asarray(np.random.default_rng(0).normal(0, 0.02, shape), jnp.float32)
    _, history = jax.lax.scan(
        step, (params, adam.init(params)), None, length=config["max_steps"]
    )
    return {name: np.asarray(values) for name, values in history.items()}
