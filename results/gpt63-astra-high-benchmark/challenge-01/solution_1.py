"""Variational TFIM refinement using exact TensorCircuit light cones."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import optax
import tensorcircuit as tc


def _windows(state, n, radius):
    # Import the named MPS axes in TensorCircuit's (left, physical, right) order.
    tensors = []
    for i in range(n):
        left = [state.bond(i - 1, i)] if i else []
        right = [state.bond(i, i + 1)] if i + 1 < n else []
        site = state[i].transpose(*left, state.site_ind(i), *right).data
        shape = (site.shape[0] if left else 1, 2, site.shape[-1] if right else 1)
        tensors.append(np.asarray(site, complex).reshape(shape))

    mps = tc.MPSCircuit(n, tensors=tensors)
    chi = max(mps.get_bond_dimensions())
    vacuum = tc.MPSCircuit(radius).get_tensors()
    windows = []
    for i in range(0, n, 2):
        # The canonical center lies inside the window, so its left and right
        # environments contract to identities on the two virtual bonds.
        mps.position(i)
        sites = vacuum + mps.get_tensors() + vacuum
        # Zero padding for batching preserves every Schmidt component.
        windows.append([
            np.pad(t, ((0, chi - t.shape[0]), (0, 0), (0, chi - t.shape[2])))
            for t in sites[i:i + 2 * radius + 2]
        ])
    return np.asarray(windows)


def _block(rotations, angles):
    c = tc.Circuit(2)
    for q in range(2):
        a, b, d = rotations[q]
        c.rz(q, theta=a)
        c.ry(q, theta=b)
        c.rz(q, theta=d)
    # The three Pauli products commute. TensorCircuit uses half-angles.
    c.rxx(0, 1, theta=2 * angles[0])
    c.ryy(0, 1, theta=2 * angles[1])
    c.rzz(0, 1, theta=2 * angles[2])
    return c.matrix()


def _local_energy(window, obs, *layers):
    # Trace the Schmidt bonds by including them as unmeasured outputs.
    mps = tc.quantum.tn2qop(SimpleNamespace(tensors=window))
    psi = tc.quantum.QuVector(list(mps.out_edges) + list(mps.ignore_edges))
    c = tc.Circuit(len(window) + 2, mps_inputs=psi)
    for layer, gates in enumerate(layers):
        for k, gate in enumerate(gates):
            i = layer + 2 * k
            c.any(i, i + 1, unitary=gate)
    mid = len(window) // 2 - 1
    return c.expectation((obs, [mid, mid + 1, mid + 2]), reuse=False).real


def _optimize(config, windows, observables):
    n, depth = config["n_qubits"], config["n_layers"]
    radius = depth + depth % 2
    cells = np.arange(n // 2)[:, None]

    def energy(params, inputs, operators):
        rotations, bonds = params
        pairs, couplings, indices = [], [], []
        offset = 0
        for layer, angles in enumerate(bonds):
            # The cone narrows by one site on each side per layer. Zero angles
            # across either end leave the boundary spins with just rotations.
            pad = radius - layer
            extra = (pad + 1) // 2
            r = jnp.pad(rotations[layer], ((pad, pad), (0, 0)))
            pairs.append(r.reshape(-1, 2, 3))
            couplings.append(jnp.pad(angles, ((extra, extra), (0, 0))))
            indices.append(offset + cells + np.arange(pad + 1))
            offset += len(pairs[-1])

        # Build each two-site circuit once, sharing gates across all cones.
        blocks = jax.vmap(_block)(jnp.concatenate(pairs), jnp.concatenate(couplings))
        layers = [blocks[idx] for idx in indices]
        return jax.vmap(_local_energy)(inputs, operators, *layers).sum()

    rng = np.random.default_rng(42)
    rotations = rng.normal(0, 0.001, (depth, n, 3))
    bonds = tuple(rng.normal(0, 0.001, (n // 2 - layer % 2, 3))
                  for layer in range(depth))
    adam = optax.adam(config["learning_rate"])

    @jax.jit
    def train(params, inputs, operators):
        def step(carry, _):
            p, state = carry
            e, grad = jax.value_and_grad(energy)(p, inputs, operators)
            updates, state = adam.update(grad, state, p)
            return (optax.apply_updates(p, updates), state), e

        initial = (params, adam.init(params))
        return jax.lax.scan(step, initial, None, length=config["max_steps"])[1]

    return np.asarray(train((rotations, bonds), windows, observables))


def run_solution(config):
    n, depth = config["n_qubits"], config["n_layers"]
    field = config["field"]

    # At each even site group the next two X terms and the two ZZ terms
    # starting there and one site to the right. Omit the last outgoing bond.
    def observable(last_bond):
        return np.asarray(tc.quantum.PauliStringSum2Dense(
            [[1, 0, 0], [0, 1, 0], [3, 3, 0], [0, 3, 3]],
            [-field, -field, -1., last_bond], numpy=True))

    with tc.runtime_dtype("complex128"):
        with tc.runtime_backend("numpy"):
            windows = _windows(config["dmrg_state"], n, depth + depth % 2)
            obs = np.stack([observable(-1.)] * (n // 2 - 1) + [observable(0.)])
        with tc.runtime_backend("jax"), tc.runtime_contractor("omeco"):
            history = _optimize(config, windows, obs)
    return {"energy_history": history}
