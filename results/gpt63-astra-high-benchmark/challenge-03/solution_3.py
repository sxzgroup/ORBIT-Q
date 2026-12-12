"""Probability-aware cooling with exact product factors between layers."""

import jax
import jax.numpy as jnp
import numpy as np
import optax
import tensorcircuit as tc


def _evolve(state, bond, rx_even, rx_odd):
    c = tc.Circuit(2, inputs=state)
    # XX and ZZ commute. TensorCircuit's rotations use half angles.
    c.rxx(0, 1, theta=2 * bond[0])
    c.rzz(0, 1, theta=2 * bond[1])
    c.rx(0, theta=rx_even)
    c.rx(1, theta=rx_odd)
    return c.state()


def _select(state):
    c = tc.Circuit(2, inputs=state)
    c.post_select(0, keep=0)
    branch = c.state()
    norm = tc.backend.norm(branch)
    return branch / norm, norm**2


def _layer(states, angles):
    evolved = jax.vmap(_evolve)(states, *angles)
    # Each event acts on a separate factor, so earlier events leave its
    # conditional probability unchanged. Perform one projection at a time.
    return jax.lax.map(_select, evolved)


def _observables(state):
    c = tc.Circuit(2, inputs=state)
    return (
        c.expectation_ps(z=[0, 1]).real,
        c.expectation_ps(z=[0]).real,
        c.expectation_ps(z=[1]).real,
        (c.expectation_ps(x=[0]) + c.expectation_ps(x=[1])).real,
    )


def run_solution(config):
    n = config["n_qubits"]
    pairs = n // 2
    steps = config["n_steps"]
    adam = optax.adam(config["learning_rate"])
    rng = np.random.default_rng(3)

    def objective(params):
        even_bonds, odd_bonds, rx = params
        # Factor k follows odd site 2k+1. All even sites are identical |0>
        # after each layer, so only their RX angles need to be reassigned.
        # On odd layers the isolated endpoints share a factor with identity
        # interaction (zero padding, no trainable bond between the endpoints).
        bonds = jnp.zeros((steps, pairs, 2))
        bonds = bonds.at[::2].set(even_bonds).at[1::2, :-1].set(odd_bonds)
        even_rx = rx[:, ::2]
        even_rx = even_rx.at[1::2].set(jnp.roll(even_rx[1::2], -1, axis=1))

        c = tc.Circuit(2)
        c.h(0)
        c.h(1)
        plus = c.state()
        initial = tc.backend.stack([plus / tc.backend.norm(plus)] * pairs)
        states, probs = jax.lax.scan(_layer, initial, (bonds, even_rx, rx[:, 1::2]))

        # Relabel the identical projected even sites back to (0,1), (2,3), ...
        # ZZ across different factors is the product of the two expectations.
        zz, ze, zo, x = jax.vmap(_observables)(states)
        interaction = zz.sum() + jnp.dot(zo[:-1], ze[1:])
        energy = -(interaction + config["transverse_field"] * x.sum()) / n
        mean_log = jnp.log(probs + 1e-12).mean()
        loss = energy - config["log_probability_weight"] * mean_log
        return loss, (energy, probs.prod(), mean_log)

    def update(carry, _):
        params, opt_state = carry
        (loss, metrics), grads = jax.value_and_grad(objective, has_aux=True)(params)
        updates, opt_state = adam.update(grads, opt_state, params)
        return (optax.apply_updates(params, updates), opt_state), (*metrics, loss)

    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        shapes = (
            ((steps + 1) // 2, pairs, 2),
            (steps // 2, pairs - 1, 2),
            (steps, n),
        )
        params = tuple(jnp.asarray(rng.normal(0, 0.1, s)) for s in shapes)
        _, history = jax.lax.scan(
            update, (params, adam.init(params)), None, length=config["max_steps"]
        )
        keys = (
            "energy_density_history",
            "success_probability_history",
            "mean_log_probability_history",
            "loss_history",
        )
        return dict(zip(keys, map(np.asarray, history)))
