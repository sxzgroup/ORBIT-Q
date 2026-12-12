"""Fit an asymmetric bit-flip channel with TensorCircuit density circuits."""

import jax
import jax.numpy as jnp
import numpy as np
import optax
import tensorcircuit as tc


def _kraus(p):
    up, down = jnp.sqrt(p)
    return (
        jnp.diag(jnp.sqrt(1.0 - p)),
        jnp.array([[0.0, down], [0.0, 0.0]]),
        jnp.array([[0.0, 0.0], [up, 0.0]]),
    )


def _probe(n, angle, kind, channel):
    c = tc.DMCircuit(n)
    # Construct H at the active precision, since c.h can cache a float32 gate.
    if kind == "ghz":
        c.apply_general_gate(tc.gates.h(), 0)
        for i in range(n - 1):
            c.cnot(i, i + 1)
    elif kind == "pairs":
        for i in range(0, n, 2):
            c.apply_general_gate(tc.gates.h(), i)
            c.cnot(i, i + 1)
            c.x(i + 1)
    elif kind == "plus":
        for i in range(n):
            c.apply_general_gate(tc.gates.h(), i)
    # The zero probe needs no preparation.
    for start in (0, 1):
        for i in range(start, n - 1, 2):
            c.rxx(i, i + 1, theta=angle)
            c.general_kraus(channel, i)
            c.general_kraus(channel, i + 1)
    return c


def _observables(n):
    # Each row selects the local Z factors of one Pauli string.
    mask = jnp.vstack((jnp.eye(n, dtype=bool), jnp.ones(n, dtype=bool)))
    return jnp.where(mask[..., None, None], tc.gates.z().tensor, tc.gates.i().tensor)


def _table(p, n, angle, observables):
    channel = _kraus(p)

    def row(kind):
        c = _probe(n, angle, kind, channel)

        def measure(ops):
            # Contract with the observable directly, avoiding a dense density matrix.
            return c.expectation(*[(op, [i]) for i, op in enumerate(ops)], reuse=False).real

        return jax.vmap(measure)(observables)

    return jnp.stack([row(kind) for kind in ("ghz", "pairs", "zero", "plus")])


def run_solution(config):
    with tc.cons.runtime_backend("jax"), tc.cons.runtime_dtype("complex128"):
        n = config["n_qubits"]
        observables = _observables(n)

        @jax.jit
        def predict(p):
            return _table(p, n, config["entangler_angle"], observables)

        target = predict(jnp.array([config["true_p01"], config["true_p10"]]))
        initial = jnp.array([config["initial_p01"], config["initial_p10"]])
        logits = jnp.log(initial / (1.0 - initial))
        adam = optax.adam(config["learning_rate"])

        def loss(r):
            return jnp.mean(jnp.square(predict(jax.nn.sigmoid(r)) - target))

        def step(carry, _):
            r, state = carry
            value, grad = jax.value_and_grad(loss)(r)
            updates, state = adam.update(grad, state, r)
            return (optax.apply_updates(r, updates), state), value

        (logits, _), history = jax.lax.scan(
            step, (logits, adam.init(logits)), None, length=config["max_steps"]
        )
        fitted = jax.nn.sigmoid(logits)
        return {
            "loss_history": np.asarray(history),
            "final_probabilities": np.asarray(fitted),
            "fitted_expectations": np.asarray(predict(fitted)),
        }
