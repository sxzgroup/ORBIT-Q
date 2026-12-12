"""TensorCircuit tensor-network optimization of local Pauli expectations."""

import jax
import jax.numpy as jnp
import numpy as np
import optax
import tensorcircuit as tc


def _cone(tape, term):
    """Walk backwards from the observable and remap the needed wires."""
    support = {q for _, q in term}
    kept = []
    for gate in reversed(tape):
        wires = gate[1:-1]
        if not support.isdisjoint(wires):
            support.update(wires)
            kept.append(gate)

    index = {q: i for i, q in enumerate(sorted(support))}
    ops = {axis: [index[q] for a, q in term if a == axis] for axis in "xyz"}
    gates = [
        (name, tuple(index[q] for q in wires), p)
        for name, *wires, p in reversed(kept)
    ]
    return len(index), gates, ops


def _loss_function(cones, active):
    lookup = {p: i for i, p in enumerate(active)}

    def loss(theta):
        angles = jnp.unstack(theta)
        objective = 0.0
        for weight, (n, gates, ops) in cones:
            circuit = tc.Circuit(n)
            # RY(pi/2)|0> = |+>, with the rotation computed in double precision.
            for i in range(n):
                circuit.ry(i, theta=np.pi / 2)
            for name, wires, p in gates:
                getattr(circuit, name)(*wires, theta=angles[lookup[p]])
            # Contract the observable directly without caching a statevector.
            objective += weight * jnp.real(circuit.expectation_ps(**ops, reuse=False))
        return -objective

    return loss


def run_solution(config):
    """Return each restart's objective immediately before every Adam update."""
    cones = [(w, _cone(config["gate_tape"], term)) for w, term in config["pauli_terms"]]
    active = sorted({p for _, (_, gates, _) in cones for _, _, p in gates})
    # Adam acts per coordinate. Parameters outside both cones have zero gradient.
    initial = np.stack([
        np.random.default_rng(config["seed"] + 100000 + i).normal(
            0.0, config["initial_parameter_scale"], config["parameter_count"]
        )[active]
        for i in range(config["n_restarts"])
    ])

    with tc.runtime_backend("jax") as backend, tc.runtime_dtype("complex128"):
        value_grad = backend.vvag(_loss_function(cones, active))
        adam = optax.adam(config["learning_rate"])

        def step(carry, _):
            theta, state = carry
            loss, grad = value_grad(theta)
            updates, state = adam.update(grad, state, theta)
            return (optax.apply_updates(theta, updates), state), -loss

        params = jnp.asarray(initial)
        _, history = jax.lax.scan(
            step, (params, adam.init(params)), None, length=config["max_steps"]
        )
        return {"observable_history": np.asarray(history).T}
