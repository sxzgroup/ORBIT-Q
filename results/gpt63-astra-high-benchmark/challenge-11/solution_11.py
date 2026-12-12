"""Open spin-1 brickwork VQE using TensorCircuit qutrits."""
import jax
import jax.numpy as jnp
import numpy as np
import optax
import tensorcircuit as tc


def run_solution(config):
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex64"), tc.runtime_contractor("greedy"):
        return _optimize(config)


def _optimize(config):
    n = config["n_sites"]
    layers = config["n_layers"]
    ne = n // 2
    rng = np.random.default_rng(config["seed"])
    shape = (layers, 3 * n + 2 * (n - 1))
    params = jnp.asarray(rng.normal(0, config["initial_parameter_scale"], shape), jnp.float32)

    sx = jnp.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]]) / jnp.sqrt(2.)
    sy = jnp.array([[0, -1j, 0], [1j, 0, -1j], [0, 1j, 0]]) / jnp.sqrt(2.)
    sz = jnp.diag(jnp.array([1., 0., -1.]))
    xy = (jnp.kron(sx, sx) + jnp.kron(sy, sy)).real
    zz = jnp.kron(sz, sz)
    dot = xy + zz
    biquad = config["beta"] * (dot @ dot)
    ion = config["single_ion_anisotropy"] * (sz @ sz)
    # Each site belongs to exactly one even bond.
    odd_h = dot + biquad
    even_h = odd_h + jnp.kron(ion, jnp.eye(3)) + jnp.kron(jnp.eye(3), ion)

    def rz(x):
        return jnp.diag(jnp.exp(-1j * x * jnp.diag(sz)))

    def rotation(angles):
        a, b, g = angles
        # Exact spin-1 exponential since Sy cubed equals Sy.
        ry = jnp.eye(3) - 1j * jnp.sin(b) * sy + (jnp.cos(b) - 1) * (sy @ sy)
        return rz(a) @ ry @ rz(g)

    def entangle(angles):
        theta, phi = angles
        return tc.backend.expm(-1j * (theta * xy + phi * zz + biquad))

    def gates(p):
        r = jax.vmap(rotation)(p[:3*n].reshape(n, 3))
        u = jax.vmap(entangle)(p[3*n:].reshape(n - 1, 2))
        # Fuse the Euler rotations into the following even-bond gates.
        even = u[:ne] @ jax.vmap(jnp.kron)(r[::2], r[1::2])
        return even, u[ne:]

    def circuit(p):
        even, odd = jax.vmap(gates)(p)
        c = tc.QuditCircuit(n, dim=3)
        for i in range(1, n, 2):
            c.x(i)
            c.x(i)  # Two cyclic shifts take |+1> to |-1>.

        # Contract a triangle of early gates before coupling the last pair
        # to the rest. The order on each wire is unchanged since i+t never
        # decreases along a wire (t counts even and odd blocks separately).
        pending = []
        for t in range(2 * layers):
            block = (even, odd)[t % 2][t // 2]
            for k, i in enumerate(range(t % 2, n - 1, 2)):
                if t == 0 or i + t <= n - 4:
                    c.any(i, i + 1, unitary=block[k])
                else:
                    pending.append((i, block[k]))
        c = tc.QuditCircuit(n, dim=3, inputs=c.state())
        for i, gate in pending:
            c.any(i, i + 1, unitary=gate)
        with tc.runtime_contractor("plain"):
            state = c.state()
        return tc.QuditCircuit(n, dim=3, inputs=state)

    def energy(c):
        return sum(c.expectation((even_h if i % 2 == 0 else odd_h, [i, i + 1])).real
                   for i in range(n - 1)) / n

    adam = optax.adam(config["learning_rate"])
    value_grad = tc.backend.value_and_grad(lambda p: energy(circuit(p)))

    def step(carry, _):
        p, opt_state = carry
        e, grad = value_grad(p)
        updates, opt_state = adam.update(grad, opt_state, p)
        return (optax.apply_updates(p, updates), opt_state), e

    @jax.jit
    def diagnostics(p):
        c = circuit(p)
        parity = jnp.eye(3) - 2 * (sz @ sz)
        strings = []
        for i in range(3):
            j = n - 1 - i
            middle = [(parity, [k]) for k in range(i + 1, j)]
            strings.append(c.expectation((sz, [i]), *middle, (sz, [j])).real)
        return energy(c), jnp.stack(strings)

    (params, _), history = jax.lax.scan(
        step, (params, adam.init(params)), None, length=config["max_steps"]
    )
    final, strings = diagnostics(params)
    return {
        "energy_density_history": np.asarray(history),
        "final_energy_density": float(final),
        "final_string_orders": np.asarray(strings),
    }
