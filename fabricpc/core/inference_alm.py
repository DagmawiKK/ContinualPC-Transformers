"""Neighbor-local primal-dual predictive coding with local coordinate scales.

PC-ALM integrates a prediction residual into an auxiliary local error state
(Seely & Gould, 2026, https://arxiv.org/abs/2605.31022).
This implementation optionally normalizes EACH constraint and its primal and
dual dynamics in consistent units. A token's scale is computed from its own
feedforward activity, held fixed during one solve and its weight update.
Predictions and Jacobians remain live and nonlinear throughout inference.

For r_i=(z_i-f_i)/s_i and local dual u_i, a factor contributes
    L_i = .5*rho*pi_i*||r_i||^2 + u_i.T*r_i.
The dynamics are z_i -= eta*s_i^2*dL/dz_i, u_i += alpha*r_i.
Learning uses -(df_i/dtheta_i).T*(rho*pi_i*r_i+u_i)/s_i.
Only the boundary factor uses the supervised target. No global backward
pass, unrolled differentiation, frozen Jacobian, or global solve is used.

This is a PC-ALM extension, not the unchanged classical PC energy. At a
feasible stationary point its feedforward credit is independent of s_i.
Finite-time nonlinear convergence is an experimental question.
"""

import math
from numbers import Integral, Real

import jax
import jax.numpy as jnp

from fabricpc.core.energy import GaussianEnergy
from fabricpc.core.inference import InferenceBase, gather_inputs
from fabricpc.core.types import GraphParams, NodeParams


def _factor(
    params,
    inputs,
    node_state,
    info,
    dual=None,
    scale=None,
    penalty=1.0,
    free_output=False,
):
    total, projected = info.node_class.forward(params, inputs, node_state, info)
    if free_output:
        projected = projected._replace(
            z_latent=projected.z_mu,
            error=jnp.zeros_like(projected.error),
            energy=jnp.zeros_like(projected.energy),
        )
        return jnp.array(0.0, dtype=projected.energy.dtype), projected
    if dual is not None:
        residual = projected.error / scale
        axes = tuple(range(1, residual.ndim))
        precision = info.energy.config.get("precision", 1.0)
        energy = 0.5 * penalty * precision * jnp.sum(residual * residual, axis=axes)
        energy = energy + jnp.sum(dual * residual, axis=axes)
        total = jnp.sum(energy)
        projected = projected._replace(energy=energy)
    return total, projected


def _local_force(params, state, clamps, structure, duals, scales, penalty):
    state = InferenceBase.zero_grads(params, state, clamps, structure)
    for name, node in structure.nodes.items():
        info = node.node_info
        if not info.in_degree:
            ns = state.nodes[name]
            state = state._replace(
                nodes={
                    **state.nodes,
                    name: ns._replace(
                        z_mu=ns.z_latent.astype(ns.z_mu.dtype),
                        error=jnp.zeros_like(ns.error),
                        energy=jnp.zeros_like(ns.energy),
                    ),
                }
            )
            continue
        inputs = gather_inputs(info, structure, state)

        def local_energy(input_values, z):
            return _factor(
                params.nodes[name],
                input_values,
                state.nodes[name]._replace(z_latent=z),
                info,
                duals.get(name),
                scales.get(name),
                penalty,
                not info.out_degree and name not in clamps,
            )

        (_, ns), (ig, sg) = jax.value_and_grad(
            local_energy, argnums=(0, 1), has_aux=True
        )(inputs, state.nodes[name].z_latent)
        ns = ns._replace(latent_grad=ns.latent_grad + sg)
        nodes = {**state.nodes, name: ns}
        for edge, g in ig.items():
            parent = structure.edges[edge].source
            nodes[parent] = nodes[parent]._replace(
                latent_grad=nodes[parent].latent_grad + g
            )
        state = state._replace(nodes=nodes)
    return state


def _local_weight_gradients(params, state, clamps, structure, duals, scales, penalty):
    # AD differentiates one factor's parameters; all communicated values are fixed.
    state, duals, scales = jax.tree.map(jax.lax.stop_gradient, (state, duals, scales))
    grads = {}
    for name, node in structure.nodes.items():
        info = node.node_info
        if not info.in_degree:
            grads[name] = NodeParams(weights={}, biases={})
            continue
        inputs = gather_inputs(info, structure, state)

        def local_energy(local_params):
            return _factor(
                local_params,
                inputs,
                state.nodes[name],
                info,
                duals.get(name),
                scales.get(name),
                penalty,
                not info.out_degree and name not in clamps,
            )[0]

        grads[name] = jax.grad(local_energy)(params.nodes[name])
    return GraphParams(nodes=grads)


class InferenceLocalALM(InferenceBase):
    """Local constraint/error integration with optional token RMS units.

    ``normalization='none'`` is ordinary PC-ALM. ``'rms'`` applies a local
    diagonal change of units to constraints, activities, and duals together.
    Scales and duals reset per sample/batch. ``dual_rate=0, normalization='none',
    penalty=1`` reduces to ordinary unclipped SGD PC.

    Use the classification trainer or ``infer_and_compute_gradients`` for
    learning. Bare state-only local gradients cannot retain auxiliary credit.
    State-only ``run_inference`` is available for evaluation.

    ``learning_average`` optionally averages the actual local weight gradients
    over the final fraction of primal iterates, before their dual updates.
    It adds parameter derivatives in that window, but no extra communication
    edges or AD through inference. It does not average nonlinear states first.
    """

    requires_auxiliary_learning_state = True

    def __init__(
        self,
        eta_infer=0.1,
        infer_steps=60,
        dual_rate=0.5,
        penalty=1.0,
        normalization="rms",
        min_scale=0.001,
        max_step=None,
        learning_average=0.0,
    ):
        if normalization not in ("none", "rms"):
            raise ValueError("normalization must be none or rms")
        for name, value in [
            ("eta_infer", eta_infer),
            ("penalty", penalty),
            ("min_scale", min_scale),
        ]:
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{name} must be finite and positive")
        if (
            isinstance(dual_rate, bool)
            or not isinstance(dual_rate, Real)
            or not math.isfinite(dual_rate)
            or dual_rate < 0
        ):
            raise ValueError("dual_rate must be finite and nonnegative")
        if (
            isinstance(infer_steps, bool)
            or not isinstance(infer_steps, Integral)
            or infer_steps < 0
        ):
            raise ValueError("infer_steps must be a nonnegative integer")
        if max_step is not None and (
            isinstance(max_step, bool)
            or not isinstance(max_step, Real)
            or not math.isfinite(max_step)
            or max_step <= 0
        ):
            raise ValueError("max_step must be finite and positive or None")
        if (
            isinstance(learning_average, bool)
            or not isinstance(learning_average, Real)
            or not math.isfinite(learning_average)
            or not 0 <= learning_average <= 1
        ):
            raise ValueError("learning_average must lie in [0, 1]")
        super().__init__(
            eta_infer=float(eta_infer),
            infer_steps=int(infer_steps),
            dual_rate=float(dual_rate),
            penalty=float(penalty),
            normalization=normalization,
            min_scale=float(min_scale),
            max_step=max_step,
            learning_average=float(learning_average),
        )

    @staticmethod
    def compute_new_latent(node_name, node_state, config):
        raise NotImplementedError("PC-ALM needs auxiliary state; use run_inference")

    @staticmethod
    def run_with_auxiliary(params, initial_state, clamps, structure):
        return InferenceLocalALM._run(params, initial_state, clamps, structure, False)[
            :3
        ]

    @staticmethod
    def _run(params, initial_state, clamps, structure, collect_learning):
        cfg = structure.config["inference"].config
        for name, node in structure.nodes.items():
            info = node.node_info
            if info.scaling_config is not None:
                raise ValueError("PC-ALM requires muPC disabled")
            if not info.in_degree and name not in clamps:
                raise ValueError(f"PC-ALM requires source {name} to be clamped")
            if (
                info.in_degree
                and info.out_degree
                and name not in clamps
                and not isinstance(info.energy, GaussianEnergy)
            ):
                raise ValueError("PC-ALM supports Gaussian hidden factors")
        names = tuple(
            n
            for n, node in structure.nodes.items()
            if node.node_info.in_degree
            and node.node_info.out_degree
            and n not in clamps
        )
        scales = {}
        for name in names:
            z = initial_state.nodes[name].z_latent
            scale = (
                jnp.sqrt(jnp.mean(z * z, axis=-1, keepdims=True))
                if cfg["normalization"] == "rms"
                else jnp.ones_like(z[..., :1])
            )
            scales[name] = jax.lax.stop_gradient(jnp.maximum(scale, cfg["min_scale"]))
        duals = {
            name: jnp.zeros_like(initial_state.nodes[name].z_latent) for name in names
        }
        average_count = max(1, math.ceil(cfg["infer_steps"] * cfg["learning_average"]))
        first_average = max(0, cfg["infer_steps"] - average_count)
        zero_trace = jax.tree.map(jnp.zeros_like, params) if collect_learning else None

        def step(t, carry):
            state, u, trace = carry
            state = _local_force(
                params, state, clamps, structure, u, scales, cfg["penalty"]
            )
            nodes = dict(state.nodes)
            for name in names:
                ns = state.nodes[name]
                s = scales[name]
                delta = -cfg["eta_infer"] * s * ns.latent_grad
                if cfg["max_step"] is not None:
                    norm = jnp.sqrt(jnp.sum(delta * delta, axis=-1, keepdims=True))
                    delta *= jnp.minimum(
                        1.0, cfg["max_step"] / jnp.maximum(norm, 1e-12)
                    )
                nodes[name] = ns._replace(z_latent=ns.z_latent + s * delta)
            state = state._replace(nodes=nodes)
            if collect_learning:

                def accumulate(total):
                    g = _local_weight_gradients(
                        params, state, clamps, structure, u, scales, cfg["penalty"]
                    )
                    return jax.tree.map(lambda a, b: a + b, total, g)

                trace = jax.lax.cond(
                    t >= first_average, accumulate, lambda total: total, trace
                )

            def update_duals(_):
                updated = {}
                for name in names:
                    info = structure.nodes[name].node_info
                    _, projected = info.node_class.forward(
                        params.nodes[name],
                        gather_inputs(info, structure, state),
                        state.nodes[name],
                        info,
                    )
                    updated[name] = (
                        u[name] + cfg["dual_rate"] * projected.error / scales[name]
                    )
                return updated

            # PC-ALM learns after its final primal step, without a final dual step.
            u = jax.lax.cond(
                t < cfg["infer_steps"] - 1, update_duals, lambda _: u, None
            )
            return state, u, trace

        state, duals, trace = jax.lax.fori_loop(
            0, cfg["infer_steps"], step, (initial_state, duals, zero_trace)
        )
        state = _local_force(
            params, state, clamps, structure, duals, scales, cfg["penalty"]
        )
        if collect_learning:
            trace = jax.tree.map(
                lambda g: g / (cfg["infer_steps"] - first_average), trace
            )
        return state, duals, scales, trace

    @staticmethod
    def run_inference(params, initial_state, clamps, structure):
        return InferenceLocalALM.run_with_auxiliary(
            params, initial_state, clamps, structure
        )[0]

    @staticmethod
    def infer_and_compute_gradients(params, initial_state, clamps, structure):
        cfg = structure.config["inference"].config
        collect = cfg["learning_average"] > 0 and cfg["infer_steps"] > 0
        state, duals, scales, grads = InferenceLocalALM._run(
            params, initial_state, clamps, structure, collect
        )
        # Seal off the inference trajectory; AD below belongs to one factor only.
        state, duals, scales = jax.tree.map(
            jax.lax.stop_gradient, (state, duals, scales)
        )
        if not collect:
            grads = _local_weight_gradients(
                params, state, clamps, structure, duals, scales, cfg["penalty"]
            )
        return grads, state
