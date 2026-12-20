from collections.abc import Iterator
from dataclasses import replace

import pytest
import torch
from torch import nn

from swarmbots.learn.action_dists.sign_magnitude_beta_action_dist import SignMagnitudeBetaConfig
from swarmbots.learn.algos.mappo.mappo_policy import MAPPOPolicy, MAPPOPolicyConfig
from swarmbots.learn.algos.mat.mat_encoder import MATEncoderConfig
from swarmbots.learn.algos.mat.mat_ind_policy import MATIndPolicy, MATIndPolicyConfig
from swarmbots.learn.algos.r_mat.r_mat_encoder import RMATEncoderConfig
from swarmbots.learn.algos.world_modeling.next_obs_pred_ppo_wrapper import NextObsPredWrapper
from swarmbots.learn.algos.world_modeling.ppo_wm_sampler import PPOWMSamples
from tests.test_mat_independent_encoders import RECURRENT_POLICIES, observations
from tests.test_model_scale import _make_env, make_policy


@pytest.fixture(scope="module", autouse=True)
def single_thread() -> Iterator[None]:
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(params=["mappo__shared", "mat_ind__shared", "mat_qcx__shared"])
def shared_policy(request: pytest.FixtureRequest) -> NextObsPredWrapper:
    torch.manual_seed(29)
    return make_policy(request.param, "5M-2L")


@torch.no_grad()
def _rollout(policy: nn.Module, obs: dict[str, torch.Tensor]) -> PPOWMSamples:
    actions, log_probs, values = policy(**obs)
    next_local = torch.randn_like(obs["local_obs"])
    next_local[..., -1] = next_local[..., -1] > 0
    active = obs["agent_mask"].unsqueeze(1)
    return PPOWMSamples(
        **obs, previous_actions=None, actions=actions, log_probs=log_probs, values=values,
        returns=values + 1, advantages=torch.ones_like(values),
        wm_actions=actions.unsqueeze(1), next_local_obs=next_local.unsqueeze(1),
        next_global_obs=torch.randn_like(obs["global_obs"]).unsqueeze(1),
        wm_target_time_mask=active.any(dim=-1), wm_agent_mask=active, wm_loss_agent_mask=active,
    )


def test_each_loss_trains_the_shared_encoder_and_only_its_own_branch(shared_policy: NextObsPredWrapper) -> None:
    batch = _rollout(shared_policy, observations())
    log_probs, values, losses, _ = shared_policy.evaluate_actions(batch)
    policy = shared_policy.policy
    shared = set(policy.actor_encoder.parameters())
    critic = set(policy.critic_encoder.parameters()) | set(policy.critic.parameters())
    branches = {
        "shared": shared,
        "value": critic,
        "policy": set(policy.parameters()) - shared - critic,
        "prediction": set(shared_policy.parameters()) - set(policy.parameters()),
    }
    for branch, loss in (
        ("policy", -log_probs[batch.agent_mask].mean()),
        ("value", (values - batch.returns).square().mean()),
        ("prediction", losses["world_model"]),
    ):
        shared_policy.zero_grad(set_to_none=True)
        loss.backward(retain_graph=True)
        touched = set()
        for name, parameters in branches.items():
            gradients = [p.grad for p in parameters if p.grad is not None]
            assert all(torch.isfinite(grad).all() for grad in gradients), (branch, name)
            if any(grad.count_nonzero() for grad in gradients):
                touched.add(name)
        assert touched == {"shared", branch}


def test_rollout_scoring_and_bootstrap_agree_with_padding(shared_policy: NextObsPredWrapper) -> None:
    obs = observations()
    active = obs["agent_mask"]
    batch = _rollout(shared_policy, obs)
    for key in ("local_obs", "hidden_local_vars"):
        obs[key] = obs[key].masked_fill(~active.unsqueeze(-1), torch.nan)
    scores, values, _, _ = shared_policy.evaluate_actions(replace(batch, **obs))
    torch.testing.assert_close(scores[active], batch.log_probs[active], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(values, batch.values)
    torch.testing.assert_close(shared_policy.predict_values(**obs), batch.values)


@torch.no_grad()
def test_only_value_uses_privileged_inputs(shared_policy: NextObsPredWrapper) -> None:
    obs = observations()
    batch = _rollout(shared_policy, obs)
    scores, values, _, _, nop_inputs = shared_policy._evaluate_actions(batch)
    nop = shared_policy.get_hyper_parameters()["next_obs_pred_wrapper"]
    assert nop["latent_source"] == "shared_encoder"
    assert nop["local_latent_dim"] == nop_inputs.shape[-1]
    encoded = shared_policy.policy.actor_encoder(batch.local_obs, batch.global_obs, agent_mask=batch.agent_mask)
    torch.testing.assert_close(nop_inputs[batch.agent_mask], encoded[batch.agent_mask])
    assert not nop_inputs[~batch.agent_mask].count_nonzero()
    for key in ("hidden_local_vars", "hidden_global_vars"):
        changed = replace(batch, **{key: obs[key] + 2.0})
        new_scores, new_values, _, _, new_nop_inputs = shared_policy._evaluate_actions(changed)
        assert not torch.allclose(new_values, values)
        torch.testing.assert_close(new_scores, scores)
        torch.testing.assert_close(new_nop_inputs, nop_inputs)


@pytest.mark.parametrize("scale", ["5M-2L", None])
def test_shared_mappo_actor_is_decentralized(scale: str | None) -> None:
    torch.manual_seed(17)
    policy = make_policy("mappo__shared", scale, use_nop=False)
    assert not any(isinstance(layer, nn.MultiheadAttention) for layer in policy.actor_encoder.modules())
    obs = observations()
    batch = _rollout(policy, obs)
    changed = obs["local_obs"].clone()
    changed[:, 1:] += 3.0
    with torch.no_grad():
        actions = policy.act(**obs, deterministic=True)
        changed_actions = policy.act(**{**obs, "local_obs": changed}, deterministic=True)
        torch.testing.assert_close(changed_actions[:, 0], actions[:, 0], rtol=0, atol=0)
        scores, values, _, _ = policy.evaluate_actions(replace(batch, local_obs=changed))
        torch.testing.assert_close(scores[:, 0], batch.log_probs[:, 0], rtol=0, atol=0)
        assert not torch.allclose(values, batch.values)
    local = obs["local_obs"].requires_grad_()
    scores, _, _, _ = policy.evaluate_actions(replace(batch, local_obs=local))
    gradient, = torch.autograd.grad(scores[:, 0].sum(), local)
    assert gradient[:, 0].count_nonzero()
    assert not gradient[:, 1:].count_nonzero()


def test_shared_mappo_rejects_an_attention_encoder() -> None:
    config = MAPPOPolicyConfig(
        shared_encoder=True, actor_encoder_config=MATEncoderConfig(use_agent_attention=True),
        continuous_config=SignMagnitudeBetaConfig(),
    )
    with pytest.raises(ValueError, match="attention"):
        MAPPOPolicy(_make_env(), config)


def test_shared_feedforward_actor_rejects_recurrent_critic() -> None:
    config = MATIndPolicyConfig(
        shared_encoder=True, critic_encoder_config=RMATEncoderConfig(), continuous_config=SignMagnitudeBetaConfig(),
    )
    with pytest.raises(ValueError, match="feed-forward"):
        MATIndPolicy(_make_env(), config)


@pytest.mark.parametrize("policy_class,config_class", RECURRENT_POLICIES)
def test_recurrent_mat_rejects_shared_encoders(policy_class: type, config_class: type) -> None:
    config = config_class(shared_encoder=True, continuous_config=SignMagnitudeBetaConfig())
    with pytest.raises(ValueError, match="feed-forward"):
        policy_class(_make_env(), config)
