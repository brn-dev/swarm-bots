from dataclasses import dataclass, field, fields, replace
from typing import Any, Mapping, Self, TypeAlias

import torch
from torch import nn
import numpy as np
from gymnasium import spaces

from swarmbots.learn.action_dists.action_dist import (
    ActionDist,
    ActionMetricInputs,
    AGENT_ACTIONS_DIM,
    ActionNetInitialization,
    ActionMetricsSplitter,
    ActionMetricsSplitterInput,
    ActionGradientEstimator,
)
from swarmbots.learn.action_dists.bernoulli_action_dist import BernoulliActionDist
from swarmbots.learn.action_dists.bernoulli_action_dist import BernoulliConfig
from swarmbots.learn.action_dists.beta_action_dist import BetaActionDist, BetaConfig
from swarmbots.learn.action_dists.continuous_action_dist import ContinuousActionDist
from swarmbots.learn.action_dists.gsde_action_dist import GSDEActionDist, GSDEConfig
from swarmbots.learn.action_dists.gumbel_softmax_sign_magnitude_action_dist import (
    GumbelSoftmaxSignMagnitudeBetaActionDist,
    GumbelSoftmaxSignMagnitudeBetaConfig,
)
from swarmbots.learn.action_dists.sign_magnitude_beta_action_dist import (
    SignMagnitudeBetaActionDist,
    SignMagnitudeBetaConfig,
)
from swarmbots.learn.action_dists.predicted_std_gaussian_action_dist import (
    PredictedStdGaussianActionDist,
    PredictedStdGaussianConfig,
)
from swarmbots.learn.action_dists.squashed_diag_gaussian_action_dist import (
    SquashedDiagGaussianActionDist,
    SquashedDiagGaussianConfig,
)
from swarmbots.learn.action_dists.temporally_correlated_action_dist import TemporallyCorrelatedActionDist
from swarmbots.learn.hybrid_action_space import HybridActionSpace
from swarmbots.learn.nn_components.nn_init import init_linear_orthogonal
from swarmbots.learn.serialization_utils import serialize_dataclass


ContinuousActionDistConfig: TypeAlias = (
    SquashedDiagGaussianConfig
    | PredictedStdGaussianConfig
    | GSDEConfig
    | BetaConfig
    | GumbelSoftmaxSignMagnitudeBetaConfig
    | SignMagnitudeBetaConfig
)

ContinuousActionDistConfigInput: TypeAlias = (
    ContinuousActionDistConfig
    | list[ContinuousActionDistConfig | None]
    | None
)


@dataclass(frozen=True)
class _ContinuousActionDistSpec:
    distribution_type: type[ActionDist]
    gradient_estimator: ActionGradientEstimator = ActionGradientEstimator.NONE
    constructor_overrides: Mapping[str, Any] = field(default_factory=dict)


_CONTINUOUS_ACTION_DIST_SPECS: dict[type, _ContinuousActionDistSpec] = {
    SquashedDiagGaussianConfig: _ContinuousActionDistSpec(
        SquashedDiagGaussianActionDist,
        ActionGradientEstimator.PATHWISE,
    ),
    PredictedStdGaussianConfig: _ContinuousActionDistSpec(
        PredictedStdGaussianActionDist,
        ActionGradientEstimator.PATHWISE,
        {"squash_output": True},
    ),
    GSDEConfig: _ContinuousActionDistSpec(
        GSDEActionDist,
        ActionGradientEstimator.PATHWISE,
        {"squash_output": True},
    ),
    BetaConfig: _ContinuousActionDistSpec(BetaActionDist, ActionGradientEstimator.PATHWISE),
    GumbelSoftmaxSignMagnitudeBetaConfig: _ContinuousActionDistSpec(
        GumbelSoftmaxSignMagnitudeBetaActionDist,
        ActionGradientEstimator.STRAIGHT_THROUGH,
    ),
    SignMagnitudeBetaConfig: _ContinuousActionDistSpec(SignMagnitudeBetaActionDist),
}


def continuous_action_gradient_estimator(
        config: ContinuousActionDistConfig,
) -> ActionGradientEstimator:
    return _continuous_action_dist_spec(config).gradient_estimator


def _continuous_action_dist_spec(config: ContinuousActionDistConfig) -> _ContinuousActionDistSpec:
    for config_type in type(config).__mro__:
        spec = _CONTINUOUS_ACTION_DIST_SPECS.get(config_type)
        if spec is not None:
            return spec
    raise TypeError(f"Unsupported continuous action config type: {type(config).__name__}")


def continuous_config_to_dicts(
        continuous_config: ContinuousActionDistConfigInput,
) -> dict[str, Any] | list[dict[str, Any] | None] | None:
    if continuous_config is None:
        return None
    if isinstance(continuous_config, list):
        return [
            serialize_dataclass(cc) if cc is not None else None
            for cc in continuous_config
        ]
    return serialize_dataclass(continuous_config)


def bernoulli_config_to_dict(
        bernoulli_config: BernoulliConfig | None,
) -> dict[str, Any] | None:
    if bernoulli_config is None:
        return None
    return serialize_dataclass(bernoulli_config)


class HybridActionDistribution(ActionDist):

    def __init__(
            self,
            latent_dim: int,
            action_space: HybridActionSpace,
            continuous_config: ContinuousActionDistConfigInput,
            bernoulli_config: BernoulliConfig | None = None,
            action_net_initialization: ActionNetInitialization = init_linear_orthogonal,
    ) -> None:
        self.action_space = action_space
        self.action_dims = action_space.agent_action_dims
        if isinstance(continuous_config, list):
            if len(continuous_config) != action_space.n_spaces:
                raise ValueError(
                    f"Expected {action_space.n_spaces} continuous configs (one per action sub-space), "
                    f"got {len(continuous_config)}."
                )
            self._continuous_configs = list(continuous_config)
        else:
            self._continuous_configs = [continuous_config] * action_space.n_spaces
        self.bernoulli_config = bernoulli_config

        gsde_indices = [
            i for i, (sub_space, config) in enumerate(
                zip(action_space.sub_spaces, self._continuous_configs, strict=True)
            )
            if isinstance(sub_space, spaces.Box) and isinstance(config, GSDEConfig)
        ]
        self.has_gsde = len(gsde_indices) > 0

        super().__init__(
            latent_dim=latent_dim,
            action_dim=action_space.total_agent_action_dim,
            action_net_initialization=None,
            init_action_net=False,
        )

        # noinspection PyTypeChecker
        self.distributions: list[ActionDist] = nn.ModuleList([
            make_proba_distribution(
                latent_dim,
                sub_space,
                sub_space_dim,
                action_net_initialization,
                cont_conf,
                bernoulli_config=bernoulli_config,
            )
            for sub_space, sub_space_dim, cont_conf
            in zip(action_space.sub_spaces, action_space.agent_action_dims, self._continuous_configs, strict=True)
        ])

    @property
    def continuous_configs(self) -> list[ContinuousActionDistConfig | None]:
        return [
            replace(config, gumbel_temperature=distribution.gumbel_temperature)
            if isinstance(distribution, GumbelSoftmaxSignMagnitudeBetaActionDist)
            else config
            for config, distribution in zip(self._continuous_configs, self.distributions, strict=True)
        ]

    def update_latent_features(self, latent_pi: torch.Tensor) -> Self:
        for dist in self.distributions:
            dist.update_latent_features(latent_pi)
        return self

    def requires_previous_actions(self) -> bool:
        return any(dist.requires_previous_actions() for dist in self.distributions)

    @property
    def sampling_depends_on_agent(self) -> bool:
        return any(dist.sampling_depends_on_agent for dist in self.distributions)

    @property
    def compile_friendly(self) -> bool:
        return all(dist.compile_friendly for dist in self.distributions)

    def get_hyper_parameters(self) -> dict[str, Any]:
        continuous_configs = self.continuous_configs
        return {
            **super().get_hyper_parameters(),
            "action_dims": list(self.action_dims),
            "has_gsde": self.has_gsde,
            "continuous_config": continuous_config_to_dicts(continuous_configs),
            "continuous_gradient_estimators": [
                None if config is None else continuous_action_gradient_estimator(config).value
                for config in continuous_configs
            ],
            "bernoulli_config": bernoulli_config_to_dict(self.bernoulli_config),
            "sub_distributions": [dist.get_hyper_parameters() for dist in self.distributions],
        }

    def sample(
            self,
            agent: int | None = None,
            previous_actions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self._sample_sub_distributions(
            sampler_name="sample",
            agent=agent,
            previous_actions=previous_actions,
        )

    def rsample(
            self,
            agent: int | None = None,
            previous_actions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self._sample_sub_distributions(
            sampler_name="rsample",
            agent=agent,
            previous_actions=previous_actions,
        )

    def _sample_sub_distributions(
            self,
            *,
            sampler_name: str,
            agent: int | None,
            previous_actions: torch.Tensor | None,
    ) -> torch.Tensor:
        split_previous_actions: tuple[torch.Tensor | None, ...]
        if previous_actions is None:
            split_previous_actions = (None,) * len(self.distributions)
        else:
            split_previous_actions = torch.split(previous_actions, self.action_dims, dim=AGENT_ACTIONS_DIM)
        actions: list[torch.Tensor] = []
        for idx, dist in enumerate(self.distributions):
            previous_action = split_previous_actions[idx]
            sampler = getattr(dist, sampler_name)
            if dist.sampling_depends_on_agent:
                actions.append(sampler(agent=agent, previous_actions=previous_action))
            else:
                actions.append(sampler(previous_actions=previous_action))
        return torch.cat(actions, dim=AGENT_ACTIONS_DIM)

    def mode(self, previous_actions: torch.Tensor | None = None) -> torch.Tensor:
        split_previous_actions: tuple[torch.Tensor | None, ...]
        if previous_actions is None:
            split_previous_actions = (None,) * len(self.distributions)
        else:
            split_previous_actions = torch.split(previous_actions, self.action_dims, dim=AGENT_ACTIONS_DIM)
        actions: list[torch.Tensor] = []
        for idx, dist in enumerate(self.distributions):
            actions.append(dist.mode(previous_actions=split_previous_actions[idx]))
        return torch.cat(actions, dim=AGENT_ACTIONS_DIM)

    def log_prob(
            self,
            actions: torch.Tensor,
            previous_actions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        split_actions = torch.split(actions, self.action_dims, dim=AGENT_ACTIONS_DIM)
        split_previous_actions: tuple[torch.Tensor | None, ...]
        if previous_actions is None:
            split_previous_actions = (None,) * len(self.distributions)
        else:
            split_previous_actions = torch.split(previous_actions, self.action_dims, dim=AGENT_ACTIONS_DIM)
        log_prob_parts: list[torch.Tensor] = []
        for idx, dist in enumerate(self.distributions):
            log_prob_parts.append(dist.log_prob(split_actions[idx], split_previous_actions[idx]))
        return torch.stack(log_prob_parts, dim=-1).sum(dim=-1)

    def get_actions_with_log_probs(
            self,
            latent_pi: torch.Tensor,
            deterministic: bool = False,
            agent: int | None = None,
            previous_actions: torch.Tensor | None = None,
            use_rsample: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._get_actions_with_log_probs_impl(
            latent_pi=latent_pi,
            deterministic=deterministic,
            agent=agent,
            previous_actions=previous_actions,
            use_rsample=use_rsample,
            on_policy=False,
        )

    def get_on_policy_actions_with_log_probs(
            self,
            latent_pi: torch.Tensor,
            deterministic: bool = False,
            agent: int | None = None,
            previous_actions: torch.Tensor | None = None,
            *,
            storage_dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._get_actions_with_log_probs_impl(
            latent_pi=latent_pi,
            deterministic=deterministic,
            agent=agent,
            previous_actions=previous_actions,
            use_rsample=False,
            on_policy=True,
            storage_dtype=storage_dtype,
        )

    def _get_actions_with_log_probs_impl(
            self,
            *,
            latent_pi: torch.Tensor,
            deterministic: bool,
            agent: int | None,
            previous_actions: torch.Tensor | None,
            use_rsample: bool,
            on_policy: bool,
            storage_dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        actions_parts: list[torch.Tensor] = []
        log_prob_parts: list[torch.Tensor] = []
        split_previous_actions: tuple[torch.Tensor | None, ...]
        if previous_actions is None:
            split_previous_actions = (None,) * len(self.distributions)
        else:
            split_previous_actions = torch.split(previous_actions, self.action_dims, dim=AGENT_ACTIONS_DIM)

        for idx, dist in enumerate(self.distributions):
            previous_action = split_previous_actions[idx]
            if on_policy:
                action_part, log_prob_part = dist._get_on_policy_actions_for_storage(
                    latent_pi=latent_pi,
                    deterministic=deterministic,
                    agent=agent if dist.sampling_depends_on_agent else None,
                    previous_actions=previous_action,
                    storage_dtype=storage_dtype,
                )
            elif dist.sampling_depends_on_agent:
                action_part, log_prob_part = dist.get_actions_with_log_probs(
                    latent_pi=latent_pi,
                    deterministic=deterministic,
                    agent=agent,
                    previous_actions=previous_action,
                    use_rsample=use_rsample,
                )
            else:
                action_part, log_prob_part = dist.get_actions_with_log_probs(
                    latent_pi=latent_pi,
                    deterministic=deterministic,
                    previous_actions=previous_action,
                    use_rsample=use_rsample,
                )
            actions_parts.append(action_part)
            log_prob_parts.append(log_prob_part)

        if on_policy and any(part.dtype != actions_parts[0].dtype for part in actions_parts):
            # Determine the emitted precision before scoring the rounded cell of each narrower head.
            dtype = actions_parts[0].dtype
            for part in actions_parts[1:]:
                dtype = torch.promote_types(dtype, part.dtype)
            for i, (dist, part) in enumerate(zip(self.distributions, actions_parts, strict=True)):
                if part.dtype == dtype:
                    continue
                sampler = type(dist).get_on_policy_actions_with_log_probs
                # Custom joint samplers own their scores even when they accept a storage dtype.
                if "get_on_policy_actions_with_log_probs" not in vars(dist) and (
                    sampler is ActionDist.get_on_policy_actions_with_log_probs
                    or sampler is ContinuousActionDist.get_on_policy_actions_with_log_probs
                ):
                    actions_parts[i] = dist.sampled_action_in_dtype(part, dtype)
                    log_prob_parts[i] = dist.log_prob(actions_parts[i], previous_actions=split_previous_actions[i])
        actions = torch.cat(actions_parts, dim=AGENT_ACTIONS_DIM)
        log_probs = torch.stack(log_prob_parts, dim=-1).sum(dim=-1)
        return actions, log_probs

    def snapshot_metric_inputs(self) -> tuple[ActionMetricInputs, ...] | None:
        # Custom metric implementations can depend on live state that the built-in snapshots do not contain.
        if type(self).get_metrics is not HybridActionDistribution.get_metrics or any(
            type(dist).get_metrics is not ActionDist.get_metrics for dist in self.distributions
        ):
            return None
        return tuple(dist.metric_inputs() for dist in self.distributions)

    @torch.no_grad()
    def get_metrics(
            self,
            actions: torch.Tensor,
            action_splitter: ActionMetricsSplitterInput = None,
            *,
            agent_mask: torch.Tensor | None = None,
            inputs: tuple[ActionMetricInputs, ...] | None = None,
    ) -> dict[str, Any]:
        splitters = self._resolve_action_splitters(action_splitter)
        split_actions = torch.split(actions, self.action_dims, dim=AGENT_ACTIONS_DIM)

        metrics: dict[str, Any] = {}
        for i, (dist, dist_actions, dist_splitter) in enumerate(
                zip(self.distributions if inputs is None else inputs, split_actions, splitters, strict=True)
        ):
            for metric_name, metric_value in dist.get_metrics(
                dist_actions, dist_splitter, agent_mask=agent_mask,
            ).items():
                prefixed_name = self._prefix_distribution_metric_name(metric_name=metric_name, index=i)
                metrics[prefixed_name] = metric_value
        return metrics

    def reset_temporal_correlations_on_ep_start(self, mask: torch.Tensor) -> None:
        for dist in self.distributions:
            if isinstance(dist, TemporallyCorrelatedActionDist):
                dist.reset_on_ep_start(mask)

    def get_temporal_correlation_state(self) -> tuple[Any, ...]:
        return tuple(
            dist.get_temporal_correlation_state()
            if isinstance(dist, TemporallyCorrelatedActionDist)
            else None
            for dist in self.distributions
        )

    def set_temporal_correlation_state(self, state: tuple[Any, ...]) -> None:
        if len(state) != len(self.distributions):
            raise ValueError(
                f"Expected temporal-correlation state for {len(self.distributions)} distributions, got {len(state)}"
            )
        for dist, dist_state in zip(self.distributions, state, strict=True):
            if isinstance(dist, TemporallyCorrelatedActionDist):
                dist.set_temporal_correlation_state(dist_state)
            elif dist_state is not None:
                raise ValueError("Received temporal-correlation state for a non-temporally-correlated distribution.")

    def reset_temporal_correlations_on_step(
            self,
            mask: torch.Tensor | None = None,
            batch_shape: tuple[int, ...] | None = None,
    ) -> None:
        for dist in self.distributions:
            if isinstance(dist, TemporallyCorrelatedActionDist):
                dist.reset_on_step(mask=mask, batch_shape=batch_shape)

    def set_std(self, std: float) -> None:
        for dist in self.distributions:
            set_std = getattr(dist, "set_std", None)
            if callable(set_std):
                set_std(std)

    def scale_std(self, multiplier: float) -> None:
        for dist in self.distributions:
            scale_std = getattr(dist, "scale_std", None)
            if callable(scale_std):
                scale_std(multiplier)

    def set_all_gumbel_temperatures(self, value: float) -> None:
        if value <= 0.0:
            raise ValueError(f"gumbel temperature must be > 0, got {value}")
        for dist in self.distributions:
            setter = getattr(dist, "set_gumbel_temperature", None)
            if callable(setter):
                setter(value)

    def set_sub_gumbel_temperature(self, sub_dist_idx: int, value: float) -> None:
        if value <= 0.0:
            raise ValueError(f"gumbel temperature must be > 0, got {value}")
        if not (0 <= sub_dist_idx < len(self.distributions)):
            raise IndexError(
                f"sub_dist_idx out of range [0, {len(self.distributions) - 1}], got {sub_dist_idx}"
            )
        setter = getattr(self.distributions[sub_dist_idx], "set_gumbel_temperature", None)
        if not callable(setter):
            raise ValueError(f"Action sub-dist {sub_dist_idx} does not support Gumbel temperature updates")
        setter(value)

    def _resolve_action_splitters(
            self,
            action_splitter: ActionMetricsSplitterInput,
    ) -> list[ActionMetricsSplitter | None]:
        if action_splitter is None:
            return [None] * len(self.distributions)
        if callable(action_splitter):
            return [action_splitter] * len(self.distributions)
        if not isinstance(action_splitter, list):
            raise TypeError(
                f"action_splitter must be callable, list of callables, or None, got {type(action_splitter)}"
            )
        if len(action_splitter) != len(self.distributions):
            raise ValueError(
                f"Expected {len(self.distributions)} action splitters, got {len(action_splitter)}"
            )
        for splitter in action_splitter:
            if splitter is not None and not callable(splitter):
                raise TypeError(f"action_splitter list entries must be callable or None, got {type(splitter)}")
        return action_splitter

    @staticmethod
    def _prefix_distribution_metric_name(metric_name: str, index: int) -> str:
        if metric_name == "act":
            return f"act{index}"
        if metric_name.startswith("act_"):
            return f"act{index}_{metric_name.removeprefix('act_')}"
        if metric_name == "std":
            return f"std{index}"
        if metric_name.startswith("std_"):
            return f"std{index}_{metric_name.removeprefix('std_')}"
        return f"act{index}_{metric_name}"


def _make_continuous_action_distribution(
        *,
        config: ContinuousActionDistConfig,
        latent_dim: int,
        action_dim: int,
        action_net_initialization: ActionNetInitialization,
) -> ActionDist:
    spec = _continuous_action_dist_spec(config)
    constructor_kwargs = {
        config_field.name: getattr(config, config_field.name)
        for config_field in fields(config)
    }
    constructor_kwargs.update(spec.constructor_overrides)
    return spec.distribution_type(
        latent_dim=latent_dim,
        action_dim=action_dim,
        action_net_initialization=action_net_initialization,
        **constructor_kwargs,
    )


def make_proba_distribution(
        latent_dim: int,
        action_space: spaces.Space,
        action_space_dim: int,
        action_net_initialization: ActionNetInitialization,
        continuous_config: ContinuousActionDistConfig | None,
        bernoulli_config: BernoulliConfig | None = None,
) -> ActionDist:
    if isinstance(action_space, spaces.Box):
        _assert_unit_box_range(action_space)
        if continuous_config is None:
            supported_configs = " | ".join(
                config_type.__name__
                for config_type in _CONTINUOUS_ACTION_DIST_SPECS
            )
            raise ValueError(
                f"Supply a ContinuousActionDistConfig ({supported_configs}) for continuous actions."
            )

        return _make_continuous_action_distribution(
            config=continuous_config,
            latent_dim=latent_dim,
            action_dim=action_space_dim,
            action_net_initialization=action_net_initialization,
        )
    elif isinstance(action_space, spaces.MultiBinary):
        return BernoulliActionDist(
            latent_dim=latent_dim,
            action_dim=action_space_dim,
            initial_prob=bernoulli_config.initial_prob if bernoulli_config is not None else None,
            action_net_initialization=action_net_initialization,
        )
    else:
        raise NotImplementedError(f"Unsupported action space type: {type(action_space)}")


def _assert_unit_box_range(space: spaces.Box, atol: float = 1e-6) -> None:
    low = np.asarray(space.low, dtype=np.float64)
    high = np.asarray(space.high, dtype=np.float64)

    if not (np.all(np.isfinite(low)) and np.all(np.isfinite(high))):
        raise ValueError(f"Box action bounds must be finite, got low/high with non-finite values: {space}")

    if not (np.allclose(low, -1.0, atol=atol) and np.allclose(high, 1.0, atol=atol)):
        raise ValueError(
            "Box action space must have bounds low=-1 and high=1 for tanh-squashed policy output. "
            f"Got low in [{low.min():.6g}, {low.max():.6g}], high in [{high.min():.6g}, {high.max():.6g}]. "
        )
