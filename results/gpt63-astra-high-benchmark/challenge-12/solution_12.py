from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import optax
import tensorcircuit as tc


@tc.set_function_backend("jax")
@tc.set_function_dtype("complex128")
def run_solution(config):
    n = config["n_qubits"]
    bonds = [
        i for layer in range(config["n_layers"])
        for i in range(layer % 2, n - 1, 2)
    ]
    # quimb2qop uses tensor iteration order for the physical legs.
    mps = config["dmrg_state"]
    ordered = SimpleNamespace(tensors=[mps[i] for i in range(n)])
    target = tc.quantum.quimb2qop(ordered)

    # Batch the native SU4 exponentials so JAX traces just one gate definition.
    su4_batch = jax.vmap(lambda p: tc.gates.su4(theta=p).tensor)

    def overlap(params):
        circuit = tc.Circuit(n)
        for i in range(1, n, 2):
            circuit.x(i)
        for i, gate in zip(bonds, su4_batch(params)):
            circuit.any(i, i + 1, unitary=gate)
        return tc.expectation(ket=circuit.quvector(), bra=target)

    def objective(params):
        z = overlap(params)
        fidelity = z.real**2 + z.imag**2
        return 1 - fidelity, fidelity

    value_grad = tc.backend.value_and_grad(objective, has_aux=True)
    adam = optax.adam(config["learning_rate"])

    def step(carry, _):
        params, state = carry
        metrics, grad = value_grad(params)
        updates, state = adam.update(grad, state, params)
        return (optax.apply_updates(params, updates), state), metrics

    rng = np.random.default_rng(config["seed"])
    initial = rng.normal(0, config["initial_parameter_scale"], (len(bonds), 15))
    params = jnp.asarray(initial)
    (params, _), (loss, fidelity) = jax.lax.scan(
        step, (params, adam.init(params)), None, length=config["max_steps"]
    )
    # The histories precede each update. Evaluate the phase at the final parameters.
    phase = np.angle(np.asarray(jax.jit(overlap)(params)))
    return {
        "loss_history": np.asarray(loss),
        "fidelity_history": np.asarray(fidelity),
        "final_parameters": np.asarray(params).ravel(),
        "final_overlap_phase": float(phase),
    }
