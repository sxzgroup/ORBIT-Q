"""Contract the grid in row-major order, sampling each completed site.

Disjoint gates commute, so each site can be prepared just before it is
needed. The sweep retains the full joint state on the open grid boundary.
"""

import jax
import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc


def _angles(cfg):
    n = cfg["grid_side"]
    r, c = np.indices((n, n))

    def term(name, x, trig):
        return cfg[name + "_scale"] * trig(cfg[name + "_frequency"] * x)

    alpha = (cfg["ry_offset"]
             + term("ry_row_sin", r + 1, np.sin)
             + term("ry_col_cos", c + 1, np.cos)
             + term("ry_diag_sin", r + c + 2, np.sin))
    gamma = (cfg["rx_offset"]
             + term("rx_row_cos", r + 1, np.cos)
             - term("rx_col_sin", c + 1, np.sin)
             + term("rx_diag_cos", r + c + 2, np.cos))
    # Index by the left or upper endpoint. A zero at a row end gives identity.
    horizontal = (cfg["rzz_offset"]
                  + term("rzz_edge_sin", r * (n - 1) + c + 1, np.sin)
                  + term("rzz_site_cos", 2 * r + c + 1, np.cos))
    horizontal[:, -1] = 0
    vertical = (cfg["rxx_offset"]
                + term("rxx_edge_cos", r * n + c + 1, np.cos)
                + term("rxx_site_sin", r + 2 * c + 1, np.sin))
    return tuple(x.ravel() for x in (alpha, horizontal, vertical[:-1], gamma))


def _sample(n, alpha, horizontal, vertical, gamma, uniforms):
    # The boundary starts with the first row and the first site below it.
    width = n + 1
    start = tc.Circuit(width)
    for q in range(width):
        start.ry(q, theta=alpha[q])
    for q in range(n - 1):
        start.rzz(q, q + 1, theta=horizontal[q])
    initial = start.state()

    def step(boundary, data):
        # Before step q the boundary contains sites q through q+n.
        # Add q+n+1 to finish the horizontal gates on q+n before its RXX.
        ry, rzz, rxx, rx, status = data
        # TensorCircuit accepts a general QuVector through mps_inputs.
        inputs = tc.Circuit(width, inputs=boundary).quvector()
        inputs = inputs.tensor_product(tc.Circuit(1).quvector())
        circuit = tc.Circuit(width + 1, mps_inputs=inputs)
        circuit.ry(width, theta=ry)
        circuit.rzz(n, width, theta=rzz)
        circuit.rxx(0, n, theta=rxx)
        circuit.rx(0, theta=rx)
        # All future gates act outside site q, so its measurement can move here.
        bit, _ = circuit.measure_jit(0, status=status)
        # projected_subsystem ignores the padded entries for retained sites.
        outcomes = jnp.pad(bit, (0, width))
        remaining = circuit.projected_subsystem(outcomes, tuple(range(1, width + 1)))
        return remaining, bit[0]

    def shot(randomness):
        steps = (alpha[width:], horizontal[n:-1], vertical[:-1],
                 gamma[:-width], randomness[:-1])
        boundary, prefix = jax.lax.scan(step, initial, steps)
        # The last vertical edge and all remaining rotations fit on the boundary.
        tail = tc.Circuit(width, inputs=boundary)
        tail.rxx(0, n, theta=vertical[-1])
        for i, angle in enumerate(gamma[-width:]):
            tail.rx(i, theta=angle)
        suffix = tail.sample(batch=1, allow_state=True, format="sample_bin",
                             status=randomness[-1])[0]
        return jnp.concatenate((prefix.astype(jnp.int32), suffix))

    return tc.backend.vmap(shot)(uniforms)


def run_solution(config):
    n = config["grid_side"]
    draws = config["n_qubits"] - (n + 1) + 1  # one joint draw for the tail
    rng = np.random.default_rng(8)
    uniforms = rng.random((config["n_samples"], draws, 1), dtype=np.float32)
    with tc.runtime_backend("jax"):
        sample = jax.jit(_sample, static_argnums=0)
        bits = sample(n, *_angles(config), uniforms)
        return {"samples": np.asarray(bits)}
