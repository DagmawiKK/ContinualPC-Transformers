"""Plain heavy-ball PC inference, with velocities local to each solve.

No energy, node-state, or local learning rule changes. With muPC enabled the
velocity integrates the existing scaled force, not an unscaled energy gradient.
There is no clipping, look-ahead, preconditioning, or latent decay here.
"""

import math
from numbers import Integral, Real
from typing import Dict

import jax
import jax.numpy as jnp

from fabricpc.core.inference import InferenceBase
from fabricpc.core.types import GraphParams, GraphState, GraphStructure


class InferenceInertial(InferenceBase):
    """Integrate ``v_next = momentum*v - eta*g; z_next = z + v_next``.

    Velocities start at zero on every ``run_inference`` call. Only unclamped
    nodes get a velocity buffer. The buffer retains sub-ULP candidate updates
    even if the corresponding addition to a latent rounds away.

    ``momentum=0`` reproduces unclipped ``InferenceSGD(latent_decay=0)``.
    Stability depends on the graph and the rate/momentum pair; defaults are
    not a convergence guarantee. The shared stateless history helpers cannot
    carry velocities and therefore are deliberately not supported. Cached
    predictions/energies retain sPC's pre-final-update timing.
    """

    def __init__(self, eta_infer=1e-3, infer_steps=20, momentum=0.9):
        if (
            isinstance(eta_infer, bool)
            or not isinstance(eta_infer, Real)
            or not math.isfinite(eta_infer)
            or eta_infer <= 0
        ):
            raise ValueError("eta_infer must be finite and positive")
        if (
            isinstance(infer_steps, bool)
            or not isinstance(infer_steps, Integral)
            or infer_steps < 0
        ):
            raise ValueError("infer_steps must be a nonnegative integer")
        if (
            isinstance(momentum, bool)
            or not isinstance(momentum, Real)
            or not math.isfinite(momentum)
            or not 0 <= momentum < 1
        ):
            raise ValueError("momentum must be finite and in [0, 1)")
        super().__init__(
            eta_infer=float(eta_infer),
            infer_steps=int(infer_steps),
            momentum=float(momentum),
        )

    @staticmethod
    def compute_new_latent(node_name, node_state, config):
        raise NotImplementedError(
            "Inertial inference requires a velocity carry. Use run_inference, "
            "not the stateless inference_step/history interface."
        )

    @staticmethod
    def run_inference(
        params: GraphParams,
        initial_state: GraphState,
        clamps: Dict[str, jnp.ndarray],
        structure: GraphStructure,
    ) -> GraphState:
        solver = structure.config["inference"]
        cls, config = type(solver), solver.config
        velocity = {
            name: jnp.zeros_like(initial_state.nodes[name].z_latent)
            for name in structure.nodes
            if name not in clamps
        }

        def step(_, carry):
            state, previous_velocity = carry
            state = cls.zero_grads(params, state, clamps, structure)
            state = cls.forward_value_and_grad(params, state, clamps, structure)
            nodes, next_velocity = dict(state.nodes), {}
            for name, old_velocity in previous_velocity.items():
                ns = state.nodes[name]
                v = (
                    config["momentum"] * old_velocity
                    - config["eta_infer"] * ns.latent_grad
                )
                next_velocity[name] = v
                nodes[name] = ns._replace(z_latent=ns.z_latent + v)
            return state._replace(nodes=nodes), next_velocity

        final, _ = jax.lax.fori_loop(
            0, config["infer_steps"], step, (initial_state, velocity)
        )
        return final
