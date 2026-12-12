"""Factor-local PC-ALM inference and parameter learning.

For each free Gaussian hidden factor, define
    r_i = (z_i - f_i(z_parents; theta_i)) / s_i
    L_i = (rho * precision_i / 2) * ||r_i||^2 + u_i.T @ r_i

Each iteration computes neighbor-local derivatives, takes the primal step
z_i -= eta * s_i^2 * dL/dz_i, then integrates u_i += dual_rate * r_i.
The last iteration omits the dual step: learning uses the dual population
that drove that primal step. Optional averaging collects local parameter
gradients after primal steps and before dual steps.

Scales are local RMS activities from initialization, held fixed during one
solve. Predictions and Jacobians always use current parent beliefs. Only
supervised boundary factors receive labels. Parameter derivatives treat
beliefs, duals and scales as constants; inference is never unrolled for
learning.

This is the existing normalized PC-ALM variant, not unchanged classical PC.
Seely & Gould (2026): https://arxiv.org/abs/2605.31022
"""

import math
from numbers import Integral, Real

import jax
import jax.numpy as jnp

from fabricpc.core.energy import GaussianEnergy
from fabricpc.core.inference import InferenceBase, gather_inputs
from fabricpc.core.types import GraphParams, GraphState, GraphStructure, NodeParams


def _factor_energy(params, inputs, node_state, info, dual, scale, penalty, free_output):
    """Evaluate one live predictor and its local augmented energy."""
    total, projected = info.node_class.forward(params, inputs, node_state, info)
    if free_output:
        # An unobserved terminal factor must not send a fictitious target.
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


def _latent_gradients(
    params, state, clamps, structure, duals, scales, penalty, *, observe_message=None
):
    """Sum self derivatives and messages to immediate parents, one factor at a time."""
    state = InferenceBase.zero_grads(params, state, clamps, structure)
    for name, node in structure.nodes.items():
        info = node.node_info
        if not info.in_degree:
            node_state = state.nodes[name]
            state = state._replace(
                nodes={
                    **state.nodes,
                    name: node_state._replace(
                        z_mu=node_state.z_latent.astype(node_state.z_mu.dtype),
                        error=jnp.zeros_like(node_state.error),
                        energy=jnp.zeros_like(node_state.energy),
                    ),
                }
            )
            continue

        def local_energy(input_values, latent):
            return _factor_energy(
                params.nodes[name],
                input_values,
                state.nodes[name]._replace(z_latent=latent),
                info,
                duals.get(name),
                scales.get(name),
                penalty,
                not info.out_degree and name not in clamps,
            )

        (_, projected), (input_grads, self_grad) = jax.value_and_grad(
            local_energy, argnums=(0, 1), has_aux=True
        )(gather_inputs(info, structure, state), state.nodes[name].z_latent)
        projected = projected._replace(latent_grad=projected.latent_grad + self_grad)
        nodes = {**state.nodes, name: projected}
        for edge, gradient in input_grads.items():
            parent = structure.edges[edge].source
            if observe_message is not None:
                observe_message(parent, gradient)
            nodes[parent] = nodes[parent]._replace(
                latent_grad=nodes[parent].latent_grad + gradient
            )
        state = state._replace(nodes=nodes)
    return state


def _parameter_gradients(params, state, clamps, structure, duals, scales, penalty):
    """Differentiate a factor's own parameters, holding all messages fixed."""
    state, duals, scales = jax.tree.map(jax.lax.stop_gradient, (state, duals, scales))
    gradients = {}
    for name, node in structure.nodes.items():
        info = node.node_info
        if not info.in_degree:
            gradients[name] = NodeParams(weights={}, biases={})
            continue
        inputs = gather_inputs(info, structure, state)

        def local_energy(local_params):
            return _factor_energy(
                local_params,
                inputs,
                state.nodes[name],
                info,
                duals.get(name),
                scales.get(name),
                penalty,
                not info.out_degree and name not in clamps,
            )[0]

        gradients[name] = jax.grad(local_energy)(params.nodes[name])
    return GraphParams(nodes=gradients)


def _initialize_auxiliary(initial_state, clamps, structure, config):
    """Validate the graph and allocate per-solve local duals and coordinate scales."""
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
        name
        for name, node in structure.nodes.items()
        if node.node_info.in_degree and node.node_info.out_degree and name not in clamps
    )
    scales, duals = {}, {}
    for name in names:
        latent = initial_state.nodes[name].z_latent
        scale = (
            jnp.sqrt(jnp.mean(latent * latent, axis=-1, keepdims=True))
            if config["normalization"] == "rms"
            else jnp.ones_like(latent[..., :1])
        )
        scales[name] = jax.lax.stop_gradient(jnp.maximum(scale, config["min_scale"]))
        duals[name] = jnp.zeros_like(latent)
    return names, scales, duals


def _primal_step(state, names, scales, config):
    nodes = dict(state.nodes)
    for name in names:
        node_state, scale = state.nodes[name], scales[name]
        # Preserve the established multiplication order.
        delta = -config["eta_infer"] * scale * node_state.latent_grad
        if config["max_step"] is not None:
            norm = jnp.sqrt(jnp.sum(delta * delta, axis=-1, keepdims=True))
            delta *= jnp.minimum(1.0, config["max_step"] / jnp.maximum(norm, 1e-12))
        nodes[name] = node_state._replace(z_latent=node_state.z_latent + scale * delta)
    return state._replace(nodes=nodes)


def _dual_step(params, state, structure, names, scales, duals, dual_rate):
    updated = {}
    for name in names:
        info = structure.nodes[name].node_info
        # Recompute residuals after the primal step, using live parents.
        _, projected = info.node_class.forward(
            params.nodes[name],
            gather_inputs(info, structure, state),
            state.nodes[name],
            info,
        )
        updated[name] = duals[name] + dual_rate * projected.error / scales[name]
    return updated


def _solve(params, initial_state, clamps, structure, collect_learning):
    config = structure.config["inference"].config
    names, scales, duals = _initialize_auxiliary(
        initial_state, clamps, structure, config
    )
    average_count = max(
        1, math.ceil(config["infer_steps"] * config["learning_average"])
    )
    first_average = max(0, config["infer_steps"] - average_count)
    gradient_sum = jax.tree.map(jnp.zeros_like, params) if collect_learning else None

    def iteration(index, carry):
        state, duals, gradient_sum = carry
        # 1. Neighbor-local forces at the current nonlinear beliefs.
        state = _latent_gradients(
            params, state, clamps, structure, duals, scales, config["penalty"]
        )
        # 2. Simultaneous primal update; clamped nodes remain fixed.
        state = _primal_step(state, names, scales, config)
        # 3. Optional local learning average, before this iteration's dual step.
        if collect_learning:

            def accumulate(total):
                gradients = _parameter_gradients(
                    params, state, clamps, structure, duals, scales, config["penalty"]
                )
                return jax.tree.map(lambda a, b: a + b, total, gradients)

            gradient_sum = jax.lax.cond(
                index >= first_average, accumulate, lambda total: total, gradient_sum
            )
        # 4. Integrate each factor's residual, except after the final primal step.
        duals = jax.lax.cond(
            index < config["infer_steps"] - 1,
            lambda _: _dual_step(
                params, state, structure, names, scales, duals, config["dual_rate"]
            ),
            lambda _: duals,
            None,
        )
        return state, duals, gradient_sum

    state, duals, gradient_sum = jax.lax.fori_loop(
        0, config["infer_steps"], iteration, (initial_state, duals, gradient_sum)
    )
    state = _latent_gradients(
        params, state, clamps, structure, duals, scales, config["penalty"]
    )
    if collect_learning:
        gradient_sum = jax.tree.map(
            lambda gradient: gradient / (config["infer_steps"] - first_average),
            gradient_sum,
        )
    return state, duals, scales, gradient_sum


class InferenceLocalALM(InferenceBase):
    """PC-ALM with local dual populations and optional local RMS coordinates.

    Train through infer_and_compute_gradients (as train_pcn does). Ordinary
    weight gradients from final beliefs would discard the dual signal.
    run_inference is for state-only evaluation; run_with_auxiliary also
    exposes duals and scales for inspection.

    normalization="none", dual_rate=0, penalty=1 and unit scales recover
    unclipped SGD PC. RMS scaling changes coordinate units, not predictions
    or Jacobians. All auxiliary state resets at the start of each solve.

    learning_average is the final fraction of primal iterates whose local
    parameter derivatives are averaged (0 uses the final iterate only).
    max_step optionally caps each token's displacement in scaled units.
    Finite-time convergence depends on the graph and step sizes.
    """

    requires_auxiliary_learning_state = True

    def __init__(
        self,
        eta_infer: float = 0.1,
        infer_steps: int = 60,
        dual_rate: float = 0.5,
        penalty: float = 1.0,
        normalization: str = "rms",
        min_scale: float = 0.001,
        max_step: float | None = None,
        learning_average: float = 0.0,
    ) -> None:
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
    def run_inference(
        params: GraphParams,
        initial_state: GraphState,
        clamps: dict[str, jax.Array],
        structure: GraphStructure,
    ) -> GraphState:
        """Infer beliefs without a parameter update."""
        return _solve(params, initial_state, clamps, structure, False)[0]

    @staticmethod
    def run_with_auxiliary(
        params: GraphParams,
        initial_state: GraphState,
        clamps: dict[str, jax.Array],
        structure: GraphStructure,
    ) -> tuple[GraphState, dict[str, jax.Array], dict[str, jax.Array]]:
        """Infer beliefs and return the final duals and coordinate scales."""
        return _solve(params, initial_state, clamps, structure, False)[:3]

    @staticmethod
    def infer_and_compute_gradients(
        params: GraphParams,
        initial_state: GraphState,
        clamps: dict[str, jax.Array],
        structure: GraphStructure,
    ) -> tuple[GraphParams, GraphState]:
        """Infer and compute local parameter gradients with auxiliary credit intact."""
        config = structure.config["inference"].config
        collect = config["learning_average"] > 0 and config["infer_steps"] > 0
        state, duals, scales, gradients = _solve(
            params, initial_state, clamps, structure, collect
        )
        state, duals, scales = jax.tree.map(
            jax.lax.stop_gradient, (state, duals, scales)
        )
        if not collect:
            gradients = _parameter_gradients(
                params, state, clamps, structure, duals, scales, config["penalty"]
            )
        return gradients, state
