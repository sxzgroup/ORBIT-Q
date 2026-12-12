"""Measurement-feedback VQE with TensorCircuit and the JAX backend."""

import jax
import jax.numpy as jnp
import numpy as np
import optax
import tensorcircuit as tc


def run_solution(config):
    backend = tc.set_backend("jax")
    tc.set_dtype("complex128")
    n = config["n_data_qubits"]
    sites = tuple(range(n))
    layers = config["n_layers"]
    batch = config["n_trajectories"]
    rng = np.random.default_rng(config["seed"])
    shape = (layers, 6, n)
    params = jnp.asarray(rng.normal(0, config["initial_parameter_scale"], shape))
    uniforms = jnp.asarray(rng.random((batch, layers, n)))
    zero = tc.Circuit(n).state()
    zeros = jnp.zeros(n, dtype=jnp.int32)

    def ancillas(bits):
        # The preceding measurement leaves this register in |bits>.
        a = tc.Circuit(n)
        for i in sites:
            a.select_gate(bits[i], [tc.gates.i(), tc.gates.x()], i)
        return a

    def joint(d, a):
        return tc.Circuit(config["n_qubits"], mps_inputs=d.quvector() | a.quvector())

    def ladder(c, offset=0):
        for i in range(offset, offset + n - 1):
            c.cnot(i, i + 1)

    def layer(carry, inputs):
        state, previous = carry
        angles, u = inputs
        ry, ay, ent, fb0, fb1, post = angles
        d = tc.Circuit(n, inputs=state)
        a = ancillas(previous)
        for i in sites:
            d.ry(i, theta=ry[i])
        for i in sites:
            a.ry(i, theta=ay[i])
        c = joint(d, a)
        for i in sites:
            c.rzz(n + i, i, theta=ent[i])
        ladder(c, n)

        # RZZ changes only phases and the CNOTs permute basis states.
        # Thus the ancilla circuit alone gives the exact Z probabilities.
        ladder(a)
        bits = a.measure_jit(*sites, status=u)[0].astype(jnp.int32)
        # Project and normalize the full entangled circuit. Entries for
        # retained sites are ignored by projected_subsystem.
        outcome = jnp.concatenate((zeros, bits))
        d = tc.Circuit(n, inputs=c.projected_subsystem(outcome, sites))
        c = joint(d, ancillas(bits))
        feedback = jnp.where(bits, fb1, fb0)
        for i in sites:
            c.rzz(n + i, i, theta=feedback[i])

        # Feedback preserves the measured basis state of the ancillas.
        d = tc.Circuit(n, inputs=c.projected_subsystem(outcome, sites))
        ladder(d)
        for i in sites:
            d.rz(i, theta=post[i])
        return (d.state(), bits), None

    def trajectory(p, u):
        (state, _), _ = jax.lax.scan(layer, (zero, zeros), (p, u))
        c = tc.Circuit(n, inputs=state)
        zz = sum(c.expectation_ps(z=[i, i + 1]) for i in range(n - 1))
        x = sum(c.expectation_ps(x=[i]) for i in sites)
        return -backend.real(zz + config["transverse_field"] * x)

    def objective(p, u):
        energies = jax.vmap(trajectory, (None, 0))(p, u)
        return jnp.mean(energies), energies

    adam = optax.adam(config["learning_rate"])
    value_grad = jax.jit(backend.value_and_grad(objective, has_aux=True))

    @jax.jit
    def update(p, opt, grad):
        updates, opt = adam.update(grad, opt, p)
        return optax.apply_updates(p, updates), opt

    opt = adam.init(params)
    history = []
    for _ in range(config["max_steps"]):
        (mean, _), grad = value_grad(params, uniforms)
        history.append(mean)
        params, opt = update(params, opt, grad)

    (_, energies), _ = value_grad(params, uniforms)
    return {
        "energy_history": np.asarray(history),
        "final_trajectory_energies": np.asarray(energies),
    }
