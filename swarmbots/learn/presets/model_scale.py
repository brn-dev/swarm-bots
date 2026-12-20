"""Explicit architecture layouts for the supported 2.5M, 5M and 10M scales.

No parameter counting, width search, or task-dependent resizing happens here.
Counts are audited separately by the inspector.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from swarmbots.learn.algos.mappo.mappo_policy import MAPPOPolicyConfig
from swarmbots.learn.algos.mat.mat_dec_policy import MATDecPolicyConfig
from swarmbots.learn.algos.mat.mat_ind_policy import MATIndPolicyConfig
from swarmbots.learn.algos.mat_orig.mat_orig_policy import MATOrigPolicyConfig
from swarmbots.learn.algos.mat_qc_base_policy import MATCriticConfig
from swarmbots.learn.algos.mat_qcx.mat_qcx_policy import MATQCXPolicyConfig
from swarmbots.learn.algos.off_policy.actor_heads import TMASACActorHeadKind
from swarmbots.learn.algos.off_policy.actor_state_critic import ActorStateCriticInputConfig
from swarmbots.learn.algos.ppo.ppo_policy import PPOPolicyConfig
from swarmbots.learn.algos.r_mat.r_mat_qcx_policy import RMATQCXPolicyConfig
from swarmbots.learn.algos.sac.tmasac_policy import TMASACPolicyConfig
from swarmbots.learn.algos.td3.td3_policy import TD3PolicyConfig
from swarmbots.learn.algos.world_modeling.next_obs_pred_ppo_wrapper import NOPWorldModelConfig
from swarmbots.learn.algos.xlstm.slstm import SLSTMTemporalSequenceModel
from swarmbots.learn.base_policy import BasePolicy
from swarmbots.learn.nn_components.feed_forward import MLPConfig
from swarmbots.learn.nn_components.deep_set import DeepSetInteractionConfig
from swarmbots.learn.nn_components.residual_mlp import ResidualMLPConfig

DEFAULT_MODEL_SCALE = "5M-2L NOP1M"
PolicyConfig = (
    PPOPolicyConfig | MAPPOPolicyConfig | MATIndPolicyConfig | MATQCXPolicyConfig
    | MATOrigPolicyConfig | TMASACPolicyConfig | TD3PolicyConfig
)


@dataclass(frozen=True)
class ScaleLayout:
    name: str
    main_parameters: int
    nop_parameters: int
    version_prefix: str
    width: int
    mlp_latent_width: int
    ff_width: int
    recurrent_actor_ff_width: int
    layers: int
    private_layers: int
    private_ff_width: int
    private_critic_ff: int
    actor_ff_width: int
    actor_head_ff_width: int
    orig_decoder_ff_width: int
    decoder_width: int
    qcx_ff_width: int
    mat_qcx_encoder_ff: int
    mat_qcx_decoder_ff: int
    shared_encoder_target: int
    mat_qcx_shared_encoder_target: int
    shared_critic_ff: int
    critic_width: int
    critic_ff: int
    state_bridge_width: int
    joint_critic_width: int
    critic_head_width: int
    gated_width: int
    ppo_backbone: tuple[int, ...]
    private_actor: tuple[int, ...]
    shared_v: tuple[int, ...]
    orig_v: tuple[int, ...]
    nop_width: int
    nop_ff: int
    nop_layers: int
    nop_projection: tuple[int, ...]
    nop_predictors: tuple[int, ...]
    revision: int = 1
    nop_ff_layers: int = 1
    decoder_layers: int = 1
    actor_head_blocks: int = 1
    critic_temporal_hidden_dim: int | None = None
    mat_actor_temporal_hidden_dim: int | None = None
    lstm_actor_temporal_hidden_dim: int | None = None
    slstm_actor_temporal_hidden_dim: int | None = None

    @property
    def version(self) -> str:
        return f"{self.version_prefix}-v{self.revision}"

    @property
    def slug(self) -> str:
        return self.name.split(" ", 1)[0]

    @property
    def actor_encoder_layers(self) -> int:
        return self.layers


# These are reviewed declarations, not widths generated from a multiplier.
# Encoder widths vary with depth to preserve local/communication capacity ratios:
# actor FFs have about twice the attention weights, critic FFs about the same.
# Feed-forward MAT-QCX reallocates encoder FF capacity to a second decoder
# block. Shared variants compensate for the wider critic input in its FFs.
# Dense LSTM widths use multiples of eight and match complete TMASAC totals to
# headwise sLSTM, including temporal projections and critic state conditioning.
# Small NOP retains the 256-wide bridge and 192-wide prediction MLPs and
# uses FF=512 at D=128 to avoid shrinking all auxiliary processing together.
SCALE_LAYOUTS = {
    "2.5M NOP0.75M": ScaleLayout(
        name="2.5M NOP0.75M",
        main_parameters=2_500_000,
        nop_parameters=750_000,
        version_prefix="2.5+0.75M",
        width=176,
        mlp_latent_width=192,
        ff_width=384,
        recurrent_actor_ff_width=384,
        layers=2,
        private_layers=1,
        private_ff_width=384,
        private_critic_ff=384,
        actor_ff_width=360,
        actor_head_ff_width=416,
        orig_decoder_ff_width=320,
        decoder_width=128,
        qcx_ff_width=256,
        mat_qcx_encoder_ff=232,
        mat_qcx_decoder_ff=256,
        shared_encoder_target=840_000,
        mat_qcx_shared_encoder_target=600_000,
        shared_critic_ff=504,
        critic_width=248,
        critic_ff=528,
        state_bridge_width=192,
        joint_critic_width=384,
        critic_head_width=128,
        gated_width=256,
        ppo_backbone=(512, 512, 384, 384),
        private_actor=(512, 384, 384),
        shared_v=(768, 384),
        orig_v=(384, 448),
        nop_width=128,
        nop_ff=512,
        nop_layers=2,
        nop_projection=(256, 256),
        nop_predictors=(192, 192),
        lstm_actor_temporal_hidden_dim=136,
        slstm_actor_temporal_hidden_dim=224,
        critic_temporal_hidden_dim=192,
    ),
    "5M-2L NOP1M": ScaleLayout(
        name="5M-2L NOP1M",
        main_parameters=5_000_000,
        nop_parameters=1_000_000,
        version_prefix="5M-2L+1M",
        width=256,
        mlp_latent_width=256,
        ff_width=424,
        recurrent_actor_ff_width=352,
        layers=2,
        private_layers=1,
        private_ff_width=512,
        private_critic_ff=512,
        actor_ff_width=512,
        actor_head_ff_width=512,
        orig_decoder_ff_width=472,
        decoder_width=160,
        qcx_ff_width=392,
        mat_qcx_encoder_ff=360,
        mat_qcx_decoder_ff=400,
        shared_encoder_target=1_730_000,
        mat_qcx_shared_encoder_target=1_310_000,
        shared_critic_ff=702,
        critic_width=380,
        critic_ff=748,
        state_bridge_width=256,
        joint_critic_width=512,
        critic_head_width=128,
        gated_width=384,
        ppo_backbone=(768, 896, 512, 512),
        private_actor=(768, 512, 512),
        shared_v=(1024, 512),
        orig_v=(256, 408),
        nop_width=192,
        nop_ff=384,
        nop_layers=2,
        nop_projection=(256, 256),
        nop_predictors=(192, 192),
        mat_actor_temporal_hidden_dim=208,
        lstm_actor_temporal_hidden_dim=168,
        slstm_actor_temporal_hidden_dim=264,
        critic_temporal_hidden_dim=256,
    ),
}

SCALE_LAYOUTS.update({
    "5M-3L NOP1M": replace(
        SCALE_LAYOUTS[DEFAULT_MODEL_SCALE],
        name="5M-3L NOP1M",
        version_prefix="5M-3L+1M",
        layers=3,
        width=212,
        ff_width=384,
        recurrent_actor_ff_width=336,
        actor_ff_width=424,
        actor_head_ff_width=616,
        qcx_ff_width=432,
        mat_qcx_encoder_ff=304,
        mat_qcx_decoder_ff=432,
        mat_qcx_shared_encoder_target=1_320_000,
        shared_critic_ff=608,
        orig_decoder_ff_width=512,
        orig_v=(256, 616),
        critic_width=316,
        critic_ff=632,
        critic_temporal_hidden_dim=208,
        mat_actor_temporal_hidden_dim=168,
        lstm_actor_temporal_hidden_dim=136,
        slstm_actor_temporal_hidden_dim=224,
    ),
    "10M-3L NOP2M": ScaleLayout(
        name="10M-3L NOP2M",
        main_parameters=10_000_000,
        nop_parameters=2_000_000,
        version_prefix="10M-3L+2M",
        width=304,
        mlp_latent_width=384,
        ff_width=776,
        recurrent_actor_ff_width=976,
        layers=3,
        private_layers=2,
        private_ff_width=512,
        private_critic_ff=1024,
        actor_ff_width=608,
        actor_head_ff_width=672,
        orig_decoder_ff_width=656,
        decoder_width=192,
        qcx_ff_width=560,
        mat_qcx_encoder_ff=480,
        mat_qcx_decoder_ff=592,
        shared_encoder_target=3_550_000,
        mat_qcx_shared_encoder_target=2_890_000,
        shared_critic_ff=852,
        critic_width=440,
        critic_ff=892,
        state_bridge_width=384,
        joint_critic_width=768,
        critic_head_width=192,
        gated_width=512,
        ppo_backbone=(1024, 1024, 768, 768),
        private_actor=(1024, 768, 768),
        shared_v=(1536, 768),
        orig_v=(512, 656),
        nop_width=256,
        nop_ff=384,
        nop_layers=3,
        nop_projection=(320, 320),
        nop_predictors=(256, 256),
        mat_actor_temporal_hidden_dim=280,
        lstm_actor_temporal_hidden_dim=184,
        slstm_actor_temporal_hidden_dim=288,
        critic_temporal_hidden_dim=256,
    ),
})

SCALE_LAYOUTS.update({
    "10M-4L NOP2M": replace(
        SCALE_LAYOUTS["10M-3L NOP2M"],
        name="10M-4L NOP2M",
        version_prefix="10M-4L+2M",
        layers=4,
        width=264,
        ff_width=608,
        recurrent_actor_ff_width=664,
        actor_ff_width=536,
        actor_head_ff_width=776,
        qcx_ff_width=600,
        mat_qcx_encoder_ff=428,
        mat_qcx_decoder_ff=616,
        shared_encoder_target=3_570_000,
        mat_qcx_shared_encoder_target=2_920_000,
        shared_critic_ff=760,
        orig_decoder_ff_width=696,
        orig_v=(512, 780),
        critic_width=384,
        critic_ff=784,
        critic_temporal_hidden_dim=220,
        mat_actor_temporal_hidden_dim=248,
        lstm_actor_temporal_hidden_dim=160,
        slstm_actor_temporal_hidden_dim=256,
    ),
    "10M-5L NOP2M": replace(
        SCALE_LAYOUTS["10M-3L NOP2M"],
        name="10M-5L NOP2M",
        version_prefix="10M-5L+2M",
        layers=5,
        width=240,
        ff_width=488,
        recurrent_actor_ff_width=480,
        actor_ff_width=472,
        actor_head_ff_width=856,
        qcx_ff_width=628,
        mat_qcx_encoder_ff=376,
        mat_qcx_decoder_ff=632,
        mat_qcx_shared_encoder_target=2_910_000,
        shared_critic_ff=684,
        orig_decoder_ff_width=724,
        orig_v=(512, 852),
        critic_width=348,
        critic_ff=700,
        critic_temporal_hidden_dim=196,
        mat_actor_temporal_hidden_dim=216,
        lstm_actor_temporal_hidden_dim=144,
        slstm_actor_temporal_hidden_dim=232,
    ),
})


def list_model_scales() -> tuple[str, ...]:
    return tuple(SCALE_LAYOUTS)


def normalize_model_scale(value: str | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        compact = "".join(value.upper().split())
        for name in SCALE_LAYOUTS:
            main, nop = name.split(" NOP")
            if compact in {name.replace(" ", ""), main, main.removesuffix("M") + "+" + nop, main + "+" + nop}:
                return name
    raise ValueError(
        f"Supported fixed model scales: {', '.join(SCALE_LAYOUTS)}; use model_scale=None for custom widths"
    )


def _layout(scale: str) -> ScaleLayout:
    return SCALE_LAYOUTS[normalize_model_scale(scale)]


def _encoder(
    config: Any, width: int, ff: list[int], layers: int, layout: ScaleLayout,
    *, temporal_hidden_dim: int | None = None,
) -> Any:
    existing_ff = config.transformer_ff_config
    if existing_ff is not None and hasattr(existing_ff, "hidden_dim"):
        ff_config = replace(existing_ff, hidden_dim=layout.gated_width)
    else:
        ff_config = MLPConfig(hidden_dims=ff)
    temporal_options = (
        {"temporal_hidden_dim": temporal_hidden_dim}
        if hasattr(config, "temporal_hidden_dim") else {}
    )
    return replace(
        config,
        d_model=width,
        nhead=4,
        num_layers=layers,
        dim_feedforward=ff[0],
        transformer_ff_config=ff_config,
        local_obs_encoder_config=MLPConfig(hidden_dims=[width, width]),
        global_obs_encoder_config=MLPConfig(hidden_dims=[width]),
        **temporal_options,
    )


def _decoder(config: Any, layout: ScaleLayout) -> Any:
    qcx = hasattr(config, "action_encoder_dims")
    width = layout.decoder_width
    updates = dict(d_model=width, nhead=4, num_layers=layout.decoder_layers)
    if qcx:
        updates.update(
            dim_feedforward=layout.qcx_ff_width, context_encoder_hidden_dims=[], action_encoder_dims=[width],
        )
    else:
        updates["dim_feedforward"] = layout.orig_decoder_ff_width
    if hasattr(config, "latent_pi_dim"):
        updates["latent_pi_dim"] = layout.width
    return replace(config, **updates)


def _critic_encoder(
    config: Any, layout: ScaleLayout, *, shared: bool = False, temporal_hidden_dim: int | None = None,
) -> Any:
    return replace(
        _encoder(
            config, layout.critic_width, [layout.private_critic_ff if shared else layout.critic_ff],
            layout.private_layers if shared else layout.layers, layout, temporal_hidden_dim=temporal_hidden_dim,
        ),
        local_obs_encoder_config=MLPConfig(hidden_dims=[layout.critic_width]),
        attention_replacement_config=None,
    )


def _nop(config: Any, layout: ScaleLayout) -> Any:
    return replace(
        config,
        nop_latent_dim=layout.nop_width,
        latent_projection_hidden_dims=list(layout.nop_projection),
        pre_predictors_hidden_dims=list(layout.nop_predictors),
        transition_model_d_model=layout.nop_width,
        transition_model_nhead=4,
        transition_model_num_layers=layout.nop_layers,
        transition_model_dim_feedforward=layout.nop_ff,
        transition_model_num_feedforward_hidden_layers=layout.nop_ff_layers,
        transition_model_coembed_hidden_dims=[layout.nop_width],
    )


def _interaction_at_width(
    config: DeepSetInteractionConfig, width: int, ff_width: int | None = None,
) -> DeepSetInteractionConfig:
    return replace(
        config,
        message_dim=width * 5 // 4 if config.message_dim is None else config.message_dim,
        hidden_dims=(ff_width or width,) if config.hidden_dims is None else config.hidden_dims,
        gate_hidden_dim=max(1, width // 4) if config.gated and config.gate_hidden_dim is None else config.gate_hidden_dim,
    )


def ppo_nop_at_scale(config: NOPWorldModelConfig, scale: str = DEFAULT_MODEL_SCALE) -> NOPWorldModelConfig:
    """Same projection/transition/prediction widths as off-policy NOP."""
    layout = _layout(scale)
    return replace(
        config,
        wm_pre_transition_dims=[*layout.nop_projection, layout.nop_width],
        wm_pre_predictors_dims=list(layout.nop_predictors),
        d_model_transition_model=layout.nop_width,
        nhead_transition_model=4,
        num_layers_transition_model=layout.nop_layers,
        dim_feedforward_transition_model=layout.nop_ff,
        transition_model_num_feedforward_hidden_layers=layout.nop_ff_layers,
        transition_model_coembed_hidden_dims=[layout.nop_width],
    )


def _residual_actor_head(layout: ScaleLayout) -> ResidualMLPConfig:
    return ResidualMLPConfig(hidden_dim=layout.actor_head_ff_width, num_blocks=layout.actor_head_blocks)


def _actor_encoder(config: Any, layout: ScaleLayout, *, temporal_hidden_dim: int | None = None) -> Any:
    encoder = _encoder(
        config, layout.width, [layout.actor_ff_width, layout.actor_ff_width], layout.actor_encoder_layers, layout,
        temporal_hidden_dim=temporal_hidden_dim,
    )
    updates = {
        "attention_replacement_config": None if encoder.use_agent_attention else MLPConfig(hidden_dims=[2 * layout.width]),
    }
    if hasattr(encoder, "inter_module_mlp"):
        updates["inter_module_mlp"] = False
    return replace(encoder, **updates)


def _value_head_at_scale(config: MATCriticConfig, layout: ScaleLayout) -> MATCriticConfig:
    return replace(
        config,
        n_local_projection_hidden_layers=1,
        n_value_regressor_hidden_layers=2,
        local_projection_hidden_dims=[layout.critic_head_width],
        value_regressor_hidden_dims=[layout.critic_head_width, layout.critic_head_width],
        interaction_config=_interaction_at_width(
            config.interaction_config, layout.critic_head_width, 2 * layout.critic_head_width,
        ),
    )


def _mlp_on_policy(config: Any, layout: ScaleLayout) -> Any:
    actor = config.actor_config
    if isinstance(config, PPOPolicyConfig):
        actor = replace(
            actor,
            hidden_dims=list(layout.ppo_backbone),
            shared_encoder_latent_dim_per_agent=layout.mlp_latent_width,
            actor_head_hidden_dims=list(layout.private_actor[:-1]),
            latent_pi_dim_per_agent=layout.private_actor[-1],
        )
        critic = replace(config.critic_config, hidden_dims=list(layout.shared_v))
    else:
        actor = replace(
            actor,
            hidden_dims=[],
            latent_dim=layout.width,
            actor_head_hidden_dims=[],
            latent_pi_dim=layout.width,
            residual_mlp_config=_residual_actor_head(layout),
        )
        return replace(
            config,
            actor_config=actor,
            actor_encoder_config=_actor_encoder(
                replace(
                    config.actor_encoder_config or config.critic_encoder_config,
                    use_agent_attention=False, act_fn_cls=actor.act_fun_class,
                ), layout,
            ),
            critic_encoder_config=replace(
                _critic_encoder(config.critic_encoder_config, layout), use_agent_attention=False,
            ),
            critic_interaction_config=_interaction_at_width(config.critic_interaction_config, layout.critic_width),
            critic_config=_value_head_at_scale(config.critic_config, layout),
        )
    return replace(config, actor_config=actor, critic_config=critic)


def _mat(config: Any, layout: ScaleLayout) -> Any:
    decentralized = isinstance(config, MATDecPolicyConfig)
    autoregressive = hasattr(config, "decoder_config")
    actor = _actor_encoder(
        replace(config.encoder_config, use_agent_attention=False) if decentralized else config.encoder_config, layout,
        temporal_hidden_dim=layout.mat_actor_temporal_hidden_dim,
    )
    critic_source = config.critic_encoder_config or config.encoder_config
    critic_encoder = _critic_encoder(
        critic_source, layout, temporal_hidden_dim=layout.critic_temporal_hidden_dim,
    )
    critic_encoder = replace(critic_encoder, use_agent_attention=True)
    updates = {"encoder_config": actor, "critic_encoder_config": critic_encoder}
    critic = config.critic_config
    if isinstance(critic, MATCriticConfig):
        critic = _value_head_at_scale(critic, layout)
    else:
        critic = replace(critic, value_head_hidden_dims=list(layout.orig_v))
    updates["critic_config"] = critic
    if autoregressive:
        decoder = _decoder(config.decoder_config, layout)
        if hasattr(decoder, "actor_head_hidden_dims"):
            decoder = replace(decoder, actor_head_hidden_dims=[layout.width])
        updates["decoder_config"] = decoder
    if hasattr(config, "actor_head_hidden_dims"):
        updates["actor_head_hidden_dims"] = [layout.width]
        updates["residual_mlp_config"] = _residual_actor_head(layout)
    return replace(config, **updates)


def _off_policy(config: Any, layout: ScaleLayout) -> Any:
    actor_config = config.actor_encoder_config
    shared = getattr(config, "shared_encoder_config", None) is not None
    critic_kind = (
        getattr(config, "critic_kind", config.joint_critic_config.kind)
        if hasattr(config, "joint_critic_config") else "transformer"
    )
    joint = critic_kind != "transformer"
    decentralized = (
        joint
        or not actor_config.use_agent_attention
        or TMASACActorHeadKind(config.actor_head_config.kind) is TMASACActorHeadKind.DECENTRALIZED
    )
    if decentralized:
        actor_config = replace(actor_config, use_agent_attention=False)
    temporal_encoder_config = config.shared_encoder_config if shared else actor_config
    temporal_model_classes = getattr(temporal_encoder_config, "temporal_model_cls", ())
    if isinstance(temporal_model_classes, type):
        temporal_model_classes = (temporal_model_classes,)
    actor_temporal_hidden_dim = (
        layout.slstm_actor_temporal_hidden_dim
        if any(issubclass(model_class, SLSTMTemporalSequenceModel) for model_class in temporal_model_classes)
        else layout.lstm_actor_temporal_hidden_dim
    )
    if shared:
        actor = _encoder(
            actor_config,
            layout.width,
            [layout.private_ff_width, layout.private_ff_width],
            layout.private_layers,
            layout,
            temporal_hidden_dim=actor_temporal_hidden_dim,
        )
    else:
        actor = _actor_encoder(
            actor_config, layout,
            temporal_hidden_dim=actor_temporal_hidden_dim,
        )
    head = replace(
        config.actor_head_config,
        hidden_dims=[layout.width],
        residual_mlp_config=(
            None if TMASACActorHeadKind(config.actor_head_config.kind) is TMASACActorHeadKind.QCX
            else _residual_actor_head(layout)
        ),
        qcx_decoder_config=_decoder(config.actor_head_config.qcx_decoder_config, layout),
    )
    critic_name = "transformer_critic_config" if hasattr(config, "transformer_critic_config") else "critic_config"
    critic = getattr(config, critic_name)
    critic_encoder_source = config.critic_encoder_config
    if critic_kind == "deepset":
        joint_config = config.joint_critic_config
        # Missing nested configs retain the existing fixed-scale templates.
        if joint_config.encoder_config is not None:
            act_fn_cls = getattr(config, "act_fn_cls", critic_encoder_source.act_fn_cls)
            critic_encoder_source = joint_config.resolved_encoder_config(act_fn_cls)
        if joint_config.head_config is not None:
            critic = joint_config.resolved_head_config()
    recurrent_critic = bool(getattr(config, "recurrent_critic", False))
    critic_encoder = _critic_encoder(
        critic_encoder_source, layout, shared=shared, temporal_hidden_dim=layout.critic_temporal_hidden_dim,
    )
    head_interaction = _interaction_at_width(
        critic.interaction_config, layout.critic_head_width, 2 * layout.critic_head_width,
    )
    critic = replace(
        critic,
        local_projection_hidden_dims=[layout.critic_head_width],
        value_regressor_hidden_dims=[layout.critic_head_width, layout.critic_head_width],
        interaction_config=head_interaction,
    )
    updates = {
        "actor_encoder_config": actor,
        "actor_head_config": head,
        "critic_encoder_config": critic_encoder,
        "nop_config": _nop(config.nop_config, layout),
        critic_name: critic,
    }
    if shared:
        updates["shared_encoder_config"] = _encoder(
            config.shared_encoder_config, layout.width,
            [layout.recurrent_actor_ff_width] if getattr(config.shared_encoder_config, "inter_module_mlp", False)
            else [layout.ff_width, layout.ff_width],
            layout.layers, layout,
            temporal_hidden_dim=actor_temporal_hidden_dim,
        )
    if joint:
        width = layout.joint_critic_width
        joint_config = config.joint_critic_config
        updates["joint_critic_config"] = replace(
            joint_config,
            kind=critic_kind,
            hidden_dims=(layout.critic_head_width, layout.critic_head_width) if critic_kind == "deepset"
            else (width, width, width),
            element_hidden_dims=(layout.critic_width,) if critic_kind == "deepset" else (width, width, width),
            encoder_config=critic_encoder if critic_kind == "deepset" else None,
            head_config=critic if critic_kind == "deepset" else None,
            interaction_config=replace(
                _interaction_at_width(joint_config.interaction_config, layout.critic_width, layout.critic_ff),
                num_layers=layout.layers,
            ) if critic_kind == "deepset" else joint_config.interaction_config,
        )
    if hasattr(config, "actor_state_critic_input_config") and isinstance(
        config.actor_state_critic_input_config, ActorStateCriticInputConfig
    ):
        updates["actor_state_critic_input_config"] = replace(
            config.actor_state_critic_input_config,
            projection_dim=layout.state_bridge_width,
            projection_hidden_dims=(layout.state_bridge_width,),
        )
    elif getattr(config, "actor_state_critic_input_config", None) == "auto":
        updates["actor_state_critic_input_config"] = (
            None
            if recurrent_critic
            else ActorStateCriticInputConfig(
                projection_dim=layout.state_bridge_width,
                projection_hidden_dims=(layout.state_bridge_width,),
            )
        )
    return replace(config, **updates)


def _policy_layout(config: PolicyConfig, scale: str) -> ScaleLayout:
    layout = _layout(scale)
    if isinstance(config, MATQCXPolicyConfig) and not isinstance(config, RMATQCXPolicyConfig):
        layout = replace(
            layout,
            revision=2,
            actor_ff_width=layout.mat_qcx_encoder_ff,
            decoder_layers=2,
            qcx_ff_width=layout.mat_qcx_decoder_ff,
            shared_encoder_target=layout.mat_qcx_shared_encoder_target,
        )
    if getattr(config, "shared_encoder", False):
        layout = replace(layout, critic_ff=layout.shared_critic_ff)
    return layout


def _resolve_config(config: PolicyConfig, layout: ScaleLayout) -> PolicyConfig:
    if isinstance(config, (PPOPolicyConfig, MAPPOPolicyConfig)):
        return _mlp_on_policy(config, layout)
    if isinstance(config, (TMASACPolicyConfig, TD3PolicyConfig)):
        return _off_policy(config, layout)
    if isinstance(config, (MATIndPolicyConfig, MATQCXPolicyConfig, MATOrigPolicyConfig)):
        return _mat(config, layout)
    raise TypeError(f"Unsupported policy configuration: {type(config).__name__}")


def model_config_at_scale(config: PolicyConfig, scale: str = DEFAULT_MODEL_SCALE) -> PolicyConfig:
    """Choose a reviewed layout by architecture, never by observed counts."""
    return _resolve_config(config, _policy_layout(config, scale))


def make_policy_at_scale(policy_class: type[BasePolicy], env: Any, config: PolicyConfig, scale: str) -> BasePolicy:
    layout = _policy_layout(config, scale)
    resolved = _resolve_config(config, layout)
    policy = policy_class(env=env, config=resolved)
    flattened_ppo = isinstance(config, PPOPolicyConfig)
    shared_public = getattr(config, "shared_encoder", False)
    actor_budget = layout.main_parameters * 2 // 5
    critic_budget = layout.main_parameters - actor_budget
    if shared_public:
        # The complete actor stays the same size as its independent counterpart.
        shared_budget = layout.shared_encoder_target
        private_actor = actor_budget - shared_budget
        private_critic = critic_budget
    elif flattened_ppo or getattr(config, "shared_encoder_config", None) is not None:
        shared_budget = layout.main_parameters * 2 // 5
        private_actor = actor_budget - shared_budget // 2
        private_critic = critic_budget - shared_budget // 2
    else:
        shared_budget = 0
        private_actor = actor_budget
        private_critic = critic_budget
    policy.model_scale = {
        "name": layout.name,
        "layout_version": layout.version,
        "depth_scope": "flattened_mlp" if flattened_ppo else "encoder",
        "actor_budget_excludes": ["one_decoder_block_attention" if layout.decoder_layers == 2 else "decoder_attention"],
        "requested": {"policy": layout.main_parameters, "nop": layout.nop_parameters},
        "role_targets": {
            "shared_encoder": shared_budget,
            "actor": private_actor,
            "critic": private_critic,
        },
        "attributed_targets": {"actor": actor_budget, "critic": critic_budget},
    }
    if shared_public:
        policy.model_scale["shared_encoder_attribution"] = "actor"
    return policy
