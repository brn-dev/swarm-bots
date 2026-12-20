"""Build learning algorithms and policy presets for registered benchmark tasks."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TypeVar

import torch
from torch import nn

from swarmbots.benchmark.registry import get_benchmark_spec, make_env
from swarmbots.learn.algos.base_algorithm import BaseAlgorithm, validate_timestep_budget
from swarmbots.learn.algos.off_policy.recurrent import validate_recurrent_episode_length
from swarmbots.learn.algos.off_policy.replay_exposure import resolve_replay_updates
from swarmbots.learn.algos.ppo.ppo import PPO, AutomaticLearningRate, StepsRolloutMode
from swarmbots.learn.algos.ppo.ppo_sampler import PPOSamplerConfig
from swarmbots.learn.algos.r_mat.r_ppo_wm_sampler import RPPOWMSamplerConfig
from swarmbots.learn.algos.sac.recurrent_sac import RecurrentSAC
from swarmbots.learn.algos.sac.sac import SAC
from swarmbots.learn.algos.td3 import DDPG, TD3, RecurrentTD3
from swarmbots.learn.algos.world_modeling.next_obs_pred_ppo_wrapper import NextObsPredWrapper, NOPWorldModelConfig
from swarmbots.learn.algos.world_modeling.ppo_wm_sampler import PPOWMSamplerConfig
from swarmbots.learn.base_policy import BasePolicy
from swarmbots.learn.env_wrappers.learn_wrappers.base_learn_env_wrapper import BaseLearnEnvWrapper
from swarmbots.learn.gsde_reset import GSDEProbabilityResetMode
from swarmbots.learn.nn_components.feed_forward import MLPConfig
from swarmbots.learn.nn_components.deep_set import DeepSetInteractionConfig
from swarmbots.learn.obs_indices import ObsIndices
from swarmbots.learn.presets.policy_factory import (
    ContinuousActionDistVariant,
    _make_base_policy,
    set_actuator_gsde_init_joint_stds,
    wrap_vec_env,
)
from swarmbots.learn.presets.policy_variants import (
    _is_ddpg_policy_variant,
    _is_deterministic_policy_variant,
    _is_off_policy_variant,
    _is_recurrent_policy_variant,
    _is_sac_policy_variant,
)
from swarmbots.learn.presets.model_scale import DEFAULT_MODEL_SCALE, normalize_model_scale, ppo_nop_at_scale
from swarmbots.learn.presets.off_policy import make_off_policy_algorithm_options, make_recurrent_replay_options
from swarmbots.learn.presets.nop import make_next_obs_pred_config
from swarmbots.learn.presets.tmasac import make_tmasac_options
from swarmbots.learn.presets.sac import make_sac_algorithm_options
from swarmbots.learn.presets.transformer import MATInitGains, MATNormalizationConfig, NOPInitGains
from swarmbots.learn.presets.variants import DEFAULT_LEARNING_VARIANT, VARIANT_CONFIGS
from swarmbots.learn.scheduling.auto_lr_updater import make_auto_lr_updater
from swarmbots.learn.scheduling.cosine_scheduler import CosineSchedulerConfig
from swarmbots.learn.scheduling.schedulers import ScheduleUnit
from swarmbots.learn.serialization_utils import serialize_value
from swarmbots.learn.swarmbots_obs_indices import build_obs_indices
from swarmbots.utils.torch_utils import seed_torch_rng


TrainingAlgorithm = TypeVar("TrainingAlgorithm", bound=BaseAlgorithm)
DEFAULT_GAMMA = 0.99


def _staggered_first_episode_lengths(*, num_envs: int, episode_length: int) -> list[int]:
    return [
        ((env_index + 1) * episode_length + num_envs - 1) // num_envs
        for env_index in range(num_envs)
    ]


def list_variants(*, include_hidden: bool = False) -> tuple[str, ...]:
    """List core presets; opt in to hidden attention and NOP controls."""
    return tuple(name for name, config in VARIANT_CONFIGS.items() if include_hidden or not config.hidden)


def _variant_options(
    variant: str, *, model_scale: str | None = DEFAULT_MODEL_SCALE, policy_kwargs: Mapping[str, Any] | None = None,
    continuous_action_dist: ContinuousActionDistVariant | None = None, use_nop: bool | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if variant not in VARIANT_CONFIGS:
        raise ValueError(f"Unknown learning variant {variant!r}. Available: {', '.join(list_variants())}")
    model_scale = normalize_model_scale(model_scale)
    config = VARIANT_CONFIGS[variant]
    if config.tmasac_variant is not None:
        policy_options, algorithm_options = make_tmasac_options(config.tmasac_variant)
    else:
        policy_options = {"policy_variant": config.policy_variant}
        algorithm_options = {}
    overrides = {} if policy_kwargs is None else policy_kwargs
    resolved_variant = overrides.get("policy_variant", policy_options["policy_variant"])
    if resolved_variant != policy_options["policy_variant"]:
        # make_training selects optimizer and replay defaults for the resolved learner below.
        algorithm_options = {}
    deterministic = _is_deterministic_policy_variant(resolved_variant)
    if deterministic or resolved_variant in {"masac__mlp_critic", "masac__deepset_critic"}:
        policy_options["mat_encoder_transformer_ff_config"] = MLPConfig(hidden_dims=[512, 512])
    default_distribution = None if deterministic else (
        "predicted_std_gaussian"
        if _is_sac_policy_variant(resolved_variant)
        else "sign_magnitude_beta"
    )
    policy_options.update(
        model_scale=model_scale,
        continuous_action_dist=default_distribution,
        use_nop=config.use_nop,
        mat_use_agent_attention=config.use_agent_attention,
    )
    if config.gated_deepset:
        policy_options["deepset_interaction_config"] = DeepSetInteractionConfig(gated=True)
    policy_options.update(overrides)
    if continuous_action_dist is not None:
        policy_options["continuous_action_dist"] = continuous_action_dist
    if use_nop is not None:
        policy_options["use_nop"] = use_nop
    return policy_options, algorithm_options


def _observation_indices(env: Any) -> ObsIndices:
    dimensions = {
        name: int(env.single_observation_space[key].shape[-1])
        for name, key in (
            ("local_obs_dim", "local_obs"),
            ("global_obs_dim", "global_obs"),
            ("hidden_local_vars_dim", "hidden_local_vars"),
            ("hidden_global_vars_dim", "hidden_global_vars"),
        )
    }
    return build_obs_indices(env_settings=env.get_settings(), **dimensions)


def _add_ppo_nop(
    policy: BasePolicy, env: BaseLearnEnvWrapper, indices: ObsIndices, options: Mapping[str, Any]
) -> BasePolicy:
    latent_dim = policy.nop_latent_dim
    transition_dim = options.get("transition_model_d_model", 128)
    init_gains = options.get("nop_init_gains", NOPInitGains())
    world_model_config = NOPWorldModelConfig(
        n_agents=env.n_agents,
        local_latent_dim=latent_dim,
        action_dim=env.action_space.total_agent_action_dim,
        world_model_loss_coef=options.get("world_model_loss_coef", 0.1),
        compile_modules=options["compile_world_model_modules"],
        compile_mode=options["policy_compile_mode"],
        act_fn_cls=options["act_fn_cls"],
        wm_pre_transition_init_gain=init_gains.pre_transition,
        transition_model_coembed_init_gain=init_gains.transition_coembed,
        transition_model_transformer_ff_init_gain=init_gains.transition_transformer_ff,
        transition_model_head_init_gain=init_gains.transition_head,
        wm_pre_predictors_init_gain=init_gains.pre_predictors,
        wm_predictor_init_gain=init_gains.predictors,
        wm_pre_transition_dims=[latent_dim],
        d_model_transition_model=transition_dim,
        nhead_transition_model=options.get("transition_model_nhead", 2),
        num_layers_transition_model=2,
        dim_feedforward_transition_model=transition_dim * 2,
        add_agent_embeddings_transition_model=options.get("nop_add_agent_embeddings_transition_model", False),
        transition_model_coembed_hidden_dims=[transition_dim],
        wm_pre_predictors_dims=[transition_dim, transition_dim],
        wm_scalar_predictor_hidden_dims=[],
        wm_angle_predictor_hidden_dims=[],
        wm_rot6d_predictor_hidden_dims=[],
        wm_binary_predictor_hidden_dims=[],
        scalar_loss_fn="smooth_l1",
        next_obs_pred_config=make_next_obs_pred_config(indices),
    )
    if options.get("model_scale") is not None:
        world_model_config = ppo_nop_at_scale(world_model_config, options["model_scale"])
    wrapped = NextObsPredWrapper(policy=policy, world_model_config=world_model_config)
    if hasattr(policy, "model_scale"):
        wrapped.model_scale = policy.model_scale
    return wrapped


def _make_policy_env(
    benchmark_id: str,
    *,
    num_envs: int,
    device: str | torch.device,
    seed: int,
    episode_length: int | None,
    scenario_kwargs: Mapping[str, object] | None,
    env_kwargs: Mapping[str, Any] | None,
    policy_options: Mapping[str, Any],
    gamma: float = DEFAULT_GAMMA,
    compile_modules: bool = False,
    additional_rng_devices: tuple[str | torch.device, ...] = (),
    allow_next_step_autoreset: bool = False,
) -> tuple[BaseLearnEnvWrapper, BasePolicy]:
    policy_options = dict(policy_options)
    policy_options["model_scale"] = normalize_model_scale(policy_options.get("model_scale"))
    is_off_policy = _is_off_policy_variant(policy_options["policy_variant"])
    use_popart = policy_options.get("use_popart", not is_off_policy)
    seed_torch_rng(seed, device, *additional_rng_devices)
    vector_env = make_env(
        benchmark_id,
        num_envs=num_envs,
        device=device,
        seed=seed,
        episode_length=episode_length,
        scenario_kwargs=scenario_kwargs,
        **dict(env_kwargs or {}),
    )
    env = vector_env
    try:
        indices = _observation_indices(vector_env)
        env = wrap_vec_env(
            vector_env=vector_env,
            obs_indices=indices,
            gamma=gamma,
            use_popart=use_popart,
            rollout_device=vector_env.device,
            allow_next_step_autoreset=allow_next_step_autoreset,
        )
        actuators_per_limb = env.actuators_dim // env.connectors_dim
        env.action_space.seed(seed)
        gsde_stds = [0.25, 0.30] if actuators_per_limb == 2 else [0.25] * actuators_per_limb
        policy_builder_options = {
            "use_popart": use_popart,
            "enc_d_model": 256,
            "enc_nhead": 4,
            "dec_d_model": 128,
            "dec_nhead": 2,
            "popart_beta": 5e-4,
            "popart_init_sigma": 0.65,
            "compile_policy_modules": compile_modules,
            "policy_compile_mode": "default",
            "compile_world_model_modules": compile_modules,
            "gsde_init_stds": gsde_stds,
            "mat_add_agent_embeddings": False,
            "act_fn_cls": nn.GELU,
            "mat_init_gains": MATInitGains(),
            "mat_normalization": MATNormalizationConfig(),
            "world_model_num_next_steps": 3,
            "assume_agent_mask_is_active_prefix": True,
        }
        policy_builder_options.update(policy_options)
        policy = _make_base_policy(env=env, obs_indices=indices, **policy_builder_options)
        if policy_builder_options["use_nop"] and not is_off_policy:
            policy = _add_ppo_nop(policy, env, indices, policy_builder_options)
        set_actuator_gsde_init_joint_stds(
            policy=policy,
            actuators_per_limb=actuators_per_limb,
            joint_stds=policy_builder_options["gsde_init_stds"],
        )
        return env, policy.to(vector_env.device)
    except BaseException:
        env.close()
        raise


def make_training(
    benchmark_id: str,
    variant: str = DEFAULT_LEARNING_VARIANT,
    *,
    num_envs: int = 1024,
    device: str | torch.device = "cuda",
    seed: int = 42,
    episode_length: int | None = None,
    scenario_kwargs: Mapping[str, object] | None = None,
    env_kwargs: Mapping[str, Any] | None = None,
    continuous_action_dist: ContinuousActionDistVariant | None = None,
    use_nop: bool | None = None,
    model_scale: str | None = DEFAULT_MODEL_SCALE,
    compile_modules: bool = False,
    rollout_steps_per_env: int | None = None,
    policy_kwargs: Mapping[str, Any] | None = None,
    algorithm_kwargs: Mapping[str, Any] | None = None,
) -> PPO | SAC | RecurrentSAC | TD3 | DDPG:
    """Create a trainer owning its wrapped environment; the caller must close it.

    Architectures and optimizer defaults come from the selected preset. Task
    settings, including episode length and settled resets, come from the registry.
    ``model_scale`` defaults to "5M-2L NOP1M": online main-policy parameters
    excluding frozen targets, plus a separate NOP budget. Pass None to use
    explicit architecture widths. Fixed 2.5M/0.75M and 10M-3L/4L/5L with 2M NOP layouts are also available;
    sizes are declared per architecture and are not fitted to task shapes.
    ``use_nop=False`` disables the auxiliary model without changing main widths.
    ``policy_kwargs`` overrides the arguments to the preset policy builder;
    ``algorithm_kwargs`` overrides arguments to PPO/SAC/RecurrentSAC/TD3/DDPG.
    For PPO, an explicit ``rollout_mode`` sets the collection target. Omitting
    ``sampler_config`` or passing None selects the preset sampler, which covers
    the full rollout rounded up to complete vector steps.
    Off-policy default batches target 1,024 learning positions independently of
    rollout size. Recurrent batches round up to whole learning sequences;
    an explicit ``batch_size`` counts sequences for recurrent learners and
    transitions for feed-forward learners. ``algorithm_kwargs["replay_exposure"]``
    sets scored replay uses per new transition (default 8). The resulting updates
    per collection cycle must be a positive integer. Registered presets default
    to ``gamma=0.99`` for the learner and for reward normalization when enabled.
    """
    policy_options, algorithm_options = _variant_options(
        variant, model_scale=model_scale, policy_kwargs=policy_kwargs, continuous_action_dist=continuous_action_dist,
        use_nop=use_nop,
    )
    algorithm_options.update(algorithm_kwargs or {})
    policy_variant = policy_options["policy_variant"]
    is_sac = _is_sac_policy_variant(policy_variant)
    is_deterministic = _is_deterministic_policy_variant(policy_variant)
    is_off_policy = _is_off_policy_variant(policy_variant)
    is_recurrent = _is_recurrent_policy_variant(
        policy_variant, td3_recurrent_actor=policy_options.get("td3_recurrent_actor", False),
    )
    is_recurrent_ppo = is_recurrent and not is_off_policy
    if (
        "use_popart" in policy_options
        and "use_popart" in algorithm_options
        and policy_options["use_popart"] != algorithm_options["use_popart"]
    ):
        raise ValueError("use_popart must agree in policy_kwargs and algorithm_kwargs")
    use_popart = policy_options.setdefault("use_popart", algorithm_options.pop("use_popart", not is_off_policy))
    gamma = algorithm_options.get("gamma", DEFAULT_GAMMA)
    if rollout_steps_per_env is None:
        rollout_steps_per_env = 1 if is_off_policy else 4
    if rollout_steps_per_env <= 0:
        raise ValueError("rollout_steps_per_env must be positive")
    if num_envs <= 0:
        raise ValueError(f"Expected num_envs > 0, got {num_envs}")
    episode_limit = get_benchmark_spec(benchmark_id).episode_length if episode_length is None else int(episode_length)
    recurrent_off_policy = is_off_policy and is_recurrent
    rollout_samples = num_envs * rollout_steps_per_env
    if is_off_policy:
        off_policy_options = make_off_policy_algorithm_options()
        if is_sac:
            off_policy_options.update(make_sac_algorithm_options())
        if recurrent_off_policy:
            off_policy_options.update(make_recurrent_replay_options())
        off_policy_options.update(algorithm_options)
        learning_steps = int(off_policy_options["learning_steps"]) if recurrent_off_policy else 1
        if learning_steps <= 0:
            raise ValueError(f"learning_steps must be > 0, got {learning_steps}")
        if recurrent_off_policy:
            validate_recurrent_episode_length(episode_limit, learning_steps)
        if recurrent_off_policy and "batch_size" not in algorithm_options:
            off_policy_options["batch_size"] = max(1, math.ceil(off_policy_options["batch_size"] / learning_steps))
        learning_positions = int(off_policy_options["batch_size"]) * learning_steps
        collection_steps = off_policy_options.setdefault("rollout_steps_per_iteration", rollout_samples)
        collection_steps = num_envs if collection_steps is None else int(collection_steps)
        rollout_steps_per_env = collection_steps // num_envs
        resolve_replay_updates(
            replay_exposure=float(off_policy_options["replay_exposure"]), rollout_steps=collection_steps,
            learning_positions_per_batch=learning_positions,
        )
    else:
        rollout_mode = algorithm_options.setdefault("rollout_mode", StepsRolloutMode(rollout_samples))
        rollout_steps_per_env = math.ceil(rollout_mode.n_steps_per_rollout / num_envs)
        rollout_samples = num_envs * rollout_steps_per_env
    training_metadata = serialize_value({
        "benchmark_id": benchmark_id,
        "learning_variant": variant,
        "training_seed": seed,
        "training_configuration": {
            "num_envs": num_envs, "device": str(device), "seed": seed,
            "episode_length": episode_limit,
            "scenario_kwargs": dict(scenario_kwargs or {}), "env_kwargs": dict(env_kwargs or {}),
            "model_scale": policy_options["model_scale"], "use_nop": policy_options["use_nop"],
            "continuous_action_dist": policy_options["continuous_action_dist"],
            "compile_modules": compile_modules, "rollout_steps_per_env": rollout_steps_per_env,
            "policy_kwargs": dict(policy_kwargs or {}), "algorithm_kwargs": dict(algorithm_kwargs or {}),
        },
    })

    def with_metadata(algorithm: TrainingAlgorithm) -> TrainingAlgorithm:
        algorithm.training_metadata = training_metadata
        return algorithm

    env_kwargs = dict(env_kwargs or {})
    if "first_episode_length" not in env_kwargs and "first_episode_lengths" not in env_kwargs:
        if episode_limit <= 0:
            raise ValueError(f"Expected episode_length > 0, got {episode_limit}")
        env_kwargs["first_episode_lengths"] = _staggered_first_episode_lengths(
            num_envs=num_envs, episode_length=episode_limit,
        )
    env, policy = _make_policy_env(
        benchmark_id,
        num_envs=num_envs,
        device=device,
        seed=seed,
        episode_length=episode_length,
        scenario_kwargs=scenario_kwargs,
        env_kwargs=env_kwargs,
        policy_options=policy_options,
        gamma=gamma,
        compile_modules=compile_modules,
        additional_rng_devices=tuple(
            algorithm_options[key] for key in ("train_device", "rollout_device", "replay_storage_device")
            if algorithm_options.get(key) is not None
        ),
    )
    vector_env = env.unwrapped
    device = vector_env.device
    try:
        shared_options = {
            "policy": policy,
            "env": env,
            "gamma": gamma,
            "train_device": device,
            "rollout_device": device,
            "record_device": device,
            "max_grad_norm": 2.0,
            "gsde_reset_mode": GSDEProbabilityResetMode(probability=1 / 6),
        }
        if is_off_policy:
            recurrent = policy.requires_recurrent_training()
            algorithm_class = RecurrentSAC if recurrent else SAC
            if is_deterministic:
                algorithm_class = DDPG if _is_ddpg_policy_variant(policy_variant) else RecurrentTD3 if recurrent else TD3
            learning_starts = max(10_000, collection_steps * 4)
            if recurrent:
                sequence_length = off_policy_options["burn_in_steps"] + off_policy_options["learning_steps"]
                learning_starts = max(learning_starts, sequence_length * num_envs)
            algorithm_config = {
                "buffer_capacity_per_env": vector_env.episode_length * 2,
                "learning_starts": learning_starts,
                "replay_storage_device": device,
                **shared_options,
                **off_policy_options,
            }
            if "buffer_capacity_per_env" not in (algorithm_kwargs or {}):
                learning_positions = algorithm_config["batch_size"]
                if recurrent:
                    learning_positions *= algorithm_config["learning_steps"]
                    minimum_sequence_capacity = (
                        algorithm_config["burn_in_steps"] + algorithm_config["learning_steps"]
                        + algorithm_config["temporal_state_store_interval"] - 1
                    )
                    algorithm_config["buffer_capacity_per_env"] = max(
                        algorithm_config["buffer_capacity_per_env"], minimum_sequence_capacity,
                    )
                algorithm_config["buffer_capacity_per_env"] = max(
                    algorithm_config["buffer_capacity_per_env"],
                    math.ceil(max(algorithm_config["learning_starts"], learning_positions) / num_envs),
                )
            return with_metadata(algorithm_class(**algorithm_config))
        n_epochs = algorithm_options.get("n_epochs", 8)
        target_kl = algorithm_options.get("target_kl", 0.002)
        if "learning_rate" in algorithm_options:
            learning_rate = algorithm_options["learning_rate"]
        else:
            if target_kl is None:
                raise ValueError("AutomaticLearningRate requires target_kl; supply a fixed learning_rate to disable it.")
            warm_lr = 1e-4
            cold_lr = warm_lr * 5e-3
            learning_rate = AutomaticLearningRate(
                initial_lr=cold_lr,
                max_lr=8e-4,
                updater=make_auto_lr_updater(
                    early_stop_epoch_decay_limit=math.ceil(n_epochs * 0.75),
                    max_kl_div=target_kl * 1.55,
                    warm_scheduler_config=CosineSchedulerConfig(
                        unit=ScheduleUnit.ITERATIONS,
                        duration=200,
                        start_value=cold_lr,
                        final_value=warm_lr,
                    ),
                ),
            )
        sampler = algorithm_options.pop("sampler_config", None)
        if sampler is None:
            sampler_options = {
                "batch_size": num_envs if is_recurrent_ppo else rollout_samples,
                "num_next_steps": policy_options.get("world_model_num_next_steps", 3),
                "compile_wm_window_helper": compile_modules,
            }
            if is_recurrent_ppo:
                sampler = RPPOWMSamplerConfig(sequence_length=rollout_steps_per_env, **sampler_options)
            elif policy_options["use_nop"]:
                sampler = PPOWMSamplerConfig(**sampler_options)
            else:
                sampler = PPOSamplerConfig(batch_size=rollout_samples)
        algorithm_config = {
            "learning_rate": learning_rate,
            "max_episode_length": vector_env.episode_length,
            "sampler_config": sampler,
            "n_epochs": n_epochs,
            "gae_lambda": 0.95,
            "clip_range": 0.05,
            "target_kl": target_kl,
            "mc_ent_coef": 1e-3,
            "vf_coef": 2.0 if use_popart else 0.5,
            "use_popart": use_popart,
            "agent_logprob_reduction": "sum" if policy_variant == "ppo" else None,
            "parameter_lr_multipliers": {},
        }
        algorithm_config.update(shared_options)
        algorithm_config.update(algorithm_options)
        return with_metadata(PPO(**algorithm_config))
    except BaseException:
        env.close()
        raise


def train(
    benchmark_id: str,
    variant: str = DEFAULT_LEARNING_VARIANT,
    *,
    total_timesteps: int = 100_000_000,
    run_dir: str | Path | None = None,
    load_path: str | Path | None = None,
    learn_kwargs: Mapping[str, Any] | None = None,
    **training_kwargs: Any,
) -> BaseAlgorithm:
    """Train a variant on a registered task, save its run, and close the environment.

    The returned trainer retains its trained policy and normalization statistics.
    ``total_timesteps`` is an absolute final counter when resuming a checkpoint.
    """
    total_timesteps = validate_timestep_budget(total_timesteps)
    options = dict(learn_kwargs or {})
    if options.get("additional_timesteps") is not None:
        raise ValueError("train() uses total_timesteps and cannot also accept additional_timesteps")
    algorithm = make_training(benchmark_id, variant, **training_kwargs)
    try:
        if load_path is not None:
            algorithm.load(load_path)
        options.setdefault("enable_command_prompt", False)
        metadata = dict(options.pop("extra_run_metadata", None) or {})
        if load_path is not None:
            metadata["load_path"] = str(Path(load_path).resolve())
        options.update(
            max_total_timesteps=total_timesteps,
            run_dir=run_dir,
            extra_run_metadata=metadata,
        )
        algorithm.learn(**options)
        return algorithm
    finally:
        algorithm.env.close()
