from __future__ import annotations

from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import ModuleType
from typing import Any
from unittest.mock import MagicMock, patch
import subprocess
import sys

import numpy as np
import pytest
import torch
from gymnasium.vector import AutoresetMode

import swarmbots.benchmark.cli as cli
import swarmbots.benchmark.evaluation as evaluation
import swarmbots.benchmark.recording as recording
import swarmbots.learn.checkpoint_recording as checkpoint_recording
from swarmbots import record_policy
from swarmbots.learn import as_benchmark_policy, make_training, record_checkpoint
from swarmbots.learn.env_wrappers.torch_feature_wise_obs_norm_wrapper import TorchFeatureWiseObsNormWrapper
from swarmbots.learn.gsde_reset import (
    GSDEResetMode, GSDEEpisodeResetMode, GSDEIntervalResetMode, GSDEProbabilityResetMode,
)
from swarmbots.mjw_env.swarm.mjw_homogeneous_swarm import MJWPreConnectedUnitLocationsConfig
from swarmbots.utils.torch_utils import seeded_torch_rng


class _RecordingEnv:
    num_envs = 2
    device = torch.device("cpu")
    autoreset_mode = AutoresetMode.SAME_STEP

    def __init__(self) -> None:
        self.steps = 0
        self.closed = False
        self.reset_seed: int | None = None
        self.recording_options: dict[str, Any] = {}

    def _observations(self) -> dict[str, torch.Tensor]:
        return {
            "local_obs": torch.full((2, 1, 1), float(self.steps)),
            "global_obs": torch.zeros(2, 1),
            "agent_mask": torch.ones(2, 1, dtype=torch.bool),
            "hidden_local_vars": torch.ones(2, 1, 1),
            "hidden_global_vars": torch.ones(2, 1),
        }

    def reset(self, *, seed: int) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        self.reset_seed = seed
        self.steps = 0
        return self._observations(), {}

    def start_video_recording(self, **kwargs: Any) -> None:
        assert self.reset_seed is not None
        self.recording_options = kwargs

    def get_video_recording_status(self) -> dict[str, bool]:
        return {"active": self.steps < 4}

    def step(self, actions: dict[str, torch.Tensor]) -> tuple:
        assert actions == {}
        self.steps += 1
        return (
            self._observations(),
            torch.zeros(2),
            torch.tensor([self.steps % 2 == 0, False]),
            torch.tensor([False, self.steps % 3 == 0]),
            {},
        )

    def close(self) -> None:
        self.closed = True


_CUDA = (pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"))


@pytest.mark.parametrize(("entry", "device", "actor_device"), [
    *((entry, "cpu", "cpu") for entry in ("evaluate", "record", "checkpoint")),
    *(pytest.param(entry, "cuda", "cuda", marks=_CUDA) for entry in ("evaluate", "record", "checkpoint")),
    *(pytest.param(entry, "cpu", "cuda", marks=_CUDA) for entry in ("evaluate", "record")),
])
def test_public_policy_runs_isolate_seeded_rng_across_construction_and_rollout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, entry: str, device: str, actor_device: str,
) -> None:
    draws: list[tuple[float, float]] = []
    fail_on_step = False

    def draw() -> None:
        draws.append((torch.rand(()).item(), torch.rand((), device=actor_device).item()))

    def make_env(*args, **kwargs):
        draw()
        env = MagicMock(num_envs=1, device=torch.device(device), autoreset_mode=AutoresetMode.SAME_STEP)
        env.unwrapped = env
        env.get_settings.return_value = {}
        observations = {key: torch.zeros(1, device=device) for key in evaluation.POLICY_OBSERVATION_KEYS}
        dones = torch.ones(1, dtype=torch.bool, device=device)
        env.reset.return_value = observations, {}
        env.step.return_value = observations, dones.float(), dones, ~dones, {"success": dones}
        env.get_video_recording_status.side_effect = [{"active": True}, {"active": False}]
        env.close.side_effect = draw
        return env

    def policy(observations, starts):
        draw()
        if fail_on_step:
            raise RuntimeError("rollout failed")
        return {}

    policy.inference_device = torch.device(actor_device)

    def make_policy_env(*args, **kwargs):
        env = make_env()
        actor = torch.nn.Linear(1, 1)
        actor.gsde_enabled = False
        return env, actor

    monkeypatch.setattr(evaluation, "make_env", make_env)
    monkeypatch.setattr(recording, "make_env", make_env)
    monkeypatch.setattr(checkpoint_recording, "_make_policy_env", make_policy_env)
    state_dict = torch.nn.Linear(1, 1).state_dict()
    monkeypatch.setattr(checkpoint_recording, "load_checkpoint", lambda path: {"policy_state_dict": state_dict, "env_state": {}})
    monkeypatch.setattr(checkpoint_recording, "apply_env_state", lambda *args: None)
    monkeypatch.setattr(checkpoint_recording, "BenchmarkPolicy", lambda *args, **kwargs: policy)

    def run(seed: int):
        before_cpu = torch.get_rng_state()
        before_cuda = torch.cuda.get_rng_state_all() if "cuda" in (device, actor_device) else []
        draws.clear()
        common = dict(num_episodes=1, seed=seed, device=device)
        try:
            if entry == "evaluate":
                evaluation.evaluate_policy(policy, "SwarmBots-WallEasy-v0", **common)
            elif entry == "record":
                record_policy(policy, "SwarmBots-WallEasy-v0", video_folder=tmp_path, **common)
            else:
                record_checkpoint("policy.pt", "SwarmBots-WallEasy-v0", "ppo", video_folder=tmp_path, **common)
        finally:
            assert torch.equal(torch.get_rng_state(), before_cpu)
            for index, previous in enumerate(before_cuda):
                assert torch.equal(torch.cuda.get_rng_state(index), previous)
        return list(draws)

    expected = run(123)
    assert len(expected) == 3  # Construction, stochastic policy, and cleanup.
    draw()
    assert run(123) == expected
    assert run(321) != expected
    fail_on_step = True
    with pytest.raises(RuntimeError, match="rollout failed"):
        run(123)
    assert draws == expected


def _check_seeded_run_before_cuda_initialization(device: str) -> None:
    assert not torch.cuda.is_initialized()
    torch.manual_seed(41)
    torch.cuda.manual_seed(47)
    with seeded_torch_rng(53, "cpu"):
        torch.manual_seed(59)
    assert not torch.cuda.is_initialized()
    if not torch.cuda.is_available():
        return

    with seeded_torch_rng(61, device):
        if device == "cpu":
            torch.manual_seed(67)
        expected = torch.Generator(device="cuda").manual_seed(67 if device == "cpu" else 61)
        torch.testing.assert_close(
            torch.rand(3, device="cuda"), torch.rand(3, device="cuda", generator=expected), atol=0, rtol=0,
        )

    for index in range(torch.cuda.device_count()):
        cuda_device = torch.device("cuda", index)
        expected_seed = 47 if index == torch.cuda.current_device() else 41
        expected = torch.Generator(device=cuda_device).manual_seed(expected_seed)
        torch.testing.assert_close(
            torch.rand(3, device=cuda_device), torch.rand(3, device=cuda_device, generator=expected), atol=0, rtol=0,
        )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_seeded_runs_preserve_pending_cuda_seeds(device: str) -> None:
    # CUDA initialization is irreversible within a process shared with other tests.
    subprocess.run([
        sys.executable, "-c", "from tests.test_policy_recording import _check_seeded_run_before_cuda_initialization; "
        f"_check_seeded_run_before_cuda_initialization({device!r})",
    ], check=True, timeout=90)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_failed_cpu_seeded_run_restores_initialized_cuda_generators() -> None:
    before_cpu = torch.get_rng_state()
    before_cuda = torch.cuda.get_rng_state_all()
    with pytest.raises(RuntimeError, match="policy failed"), seeded_torch_rng(71, "cpu"):
        torch.manual_seed(73)
        torch.rand(3)
        raise RuntimeError("policy failed")

    torch.testing.assert_close(torch.get_rng_state(), before_cpu)
    for actual, expected in zip(torch.cuda.get_rng_state_all(), before_cuda, strict=True):
        torch.testing.assert_close(actual, expected)


def test_overlapping_seeded_runs_preserve_both_streams_and_the_callers_rng() -> None:
    caller_state = torch.get_rng_state()
    attempting = Event()
    entered = Event()
    finished_first_draw = Event()

    def second_run() -> torch.Tensor:
        attempting.set()
        with seeded_torch_rng(321, "cpu"):
            entered.set()
            assert finished_first_draw.wait(timeout=10)
            return torch.rand(4)

    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            with seeded_torch_rng(123, "cpu"):
                second = pool.submit(second_run)
                assert attempting.wait(timeout=10)
                # Give an unprotected caller time to reseed between the first seed and its draw.
                entered.wait(timeout=0.2)
                first_draw = torch.rand(4)
        finally:
            finished_first_draw.set()
        second_draw = second.result(timeout=10)

    assert torch.equal(torch.get_rng_state(), caller_state)
    for draw, seed in ((first_draw, 123), (second_draw, 321)):
        torch.testing.assert_close(draw, torch.rand(4, generator=torch.Generator().manual_seed(seed)))


def test_recording_uses_reset_observations_and_resets_policy_state_for_each_done_lane(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = _RecordingEnv()
    environment_options: dict[str, Any] = {}

    def make_env(benchmark_id: str, **kwargs: Any) -> _RecordingEnv:
        assert benchmark_id == "SwarmBots-WallEasy-v0"
        environment_options.update(kwargs)
        return env

    monkeypatch.setattr(recording, "make_env", make_env)
    starts: list[list[bool]] = []

    def policy(observations: Mapping[str, torch.Tensor], episode_starts: torch.Tensor) -> dict[str, torch.Tensor]:
        assert set(observations) == {"local_obs", "global_obs", "agent_mask"}
        assert torch.is_inference_mode_enabled()
        assert observations["local_obs"][0, 0, 0] == len(starts)
        starts.append(episode_starts.tolist())
        return {}

    output = record_policy(
        policy,
        "SwarmBots-WallEasy-v0",
        video_folder=tmp_path,
        num_episodes=5,
        max_parallel_episodes=2,
        seed=123,
        width=320,
        height=240,
        camera="overview",
    )
    assert output == tmp_path
    assert environment_options["num_envs"] == 2
    assert env.reset_seed == 123
    assert env.recording_options["num_episodes"] == 5
    assert env.recording_options["max_parallel_episodes"] == 2
    assert env.recording_options["camera"] == "overview"
    assert env.recording_options["width"] == 320
    assert env.recording_options["height"] == 240
    assert starts == [[True, True], [False, False], [True, False], [False, True]]
    assert env.closed


@pytest.mark.parametrize("autoreset_mode", [AutoresetMode.SAME_STEP, AutoresetMode.NEXT_STEP])
@pytest.mark.parametrize("episode_lengths", [(1, 1), (2, 3)])
def test_recording_preserves_recurrent_history_across_recycled_lanes(
    autoreset_mode: AutoresetMode,
    episode_lengths: tuple[int, int],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class HistoryEnv(_RecordingEnv):
        def __init__(self) -> None:
            super().__init__()
            self.autoreset_mode = autoreset_mode
            self.elapsed_steps = torch.zeros(2, dtype=torch.long)
            self.pending_resets = torch.zeros(2, dtype=torch.bool)
            self.completed_episodes = 0
            self.executed_actions: list[tuple[float, int]] = []

        def _observations(self) -> dict[str, torch.Tensor]:
            observations = super()._observations()
            observations["local_obs"] = torch.where(self.pending_resets, 99.0, 1.0).view(2, 1, 1)
            return observations

        def reset(
            self, *, seed: int | None = None, options: dict[str, Any] | None = None,
        ) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
            reset_mask = torch.ones(2, dtype=torch.bool) if options is None else options["reset_mask"]
            self.elapsed_steps[reset_mask] = 0
            self.pending_resets[reset_mask] = False
            return self._observations(), {}

        def get_video_recording_status(self) -> dict[str, bool]:
            return {"active": self.completed_episodes < 6}

        def start_video_recording(self, **kwargs: Any) -> None:
            pass

        def step(self, actions: dict[str, torch.Tensor]) -> tuple:
            active_lanes = ~self.pending_resets
            for lane in torch.nonzero(active_lanes).flatten().tolist():
                self.executed_actions.append((float(actions["actuators"][lane, 0, 0]), int(self.elapsed_steps[lane]) + 1))
            self.elapsed_steps[self.pending_resets] = 0
            self.elapsed_steps[active_lanes] += 1
            dones = active_lanes & (self.elapsed_steps == torch.tensor(episode_lengths))
            self.completed_episodes += int(dones.sum())
            self.pending_resets = dones if autoreset_mode is AutoresetMode.NEXT_STEP else torch.zeros_like(dones)
            if autoreset_mode is AutoresetMode.SAME_STEP:
                self.elapsed_steps[dones] = 0
            terminations = dones & torch.tensor([True, False])
            truncations = dones & ~terminations
            return self._observations(), torch.zeros(2), terminations, truncations, {}

    env = HistoryEnv()
    monkeypatch.setattr(recording, "make_env", lambda *args, **kwargs: env)
    history = torch.zeros(2)

    def policy(observations: Mapping[str, torch.Tensor], starts: torch.Tensor) -> dict[str, torch.Tensor]:
        history[starts] = 0.0
        history.add_(observations["local_obs"][:, 0, 0])
        return {"actuators": history.view(2, 1, 1).clone()}

    record_policy(
        policy, "SwarmBots-WallEasy-v0", video_folder=tmp_path,
        num_episodes=6, max_parallel_episodes=2, env_kwargs={"autoreset_mode": autoreset_mode},
    )

    assert env.completed_episodes >= 6
    assert all(actual == expected for actual, expected in env.executed_actions)
    assert env.closed


def test_recording_closes_environment_when_policy_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = _RecordingEnv()
    monkeypatch.setattr(recording, "make_env", lambda *args, **kwargs: env)

    def policy(observations: Any, episode_starts: torch.Tensor) -> dict[str, torch.Tensor]:
        raise RuntimeError("actor failed")

    with pytest.raises(RuntimeError, match="actor failed"):
        record_policy(policy, "SwarmBots-WallEasy-v0", video_folder=tmp_path)
    assert env.closed


@pytest.mark.integration
def test_next_step_recording_preserves_history_and_complete_videos(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import swarmbots.mjw_env.mjw_live_recording as live_recording

    env = recording.make_env(
        "SwarmBots-WallEasy-v0", num_envs=2, device="cpu", episode_length=3,
        first_episode_lengths=[1, 3], autoreset_mode=AutoresetMode.NEXT_STEP,
        compile_tensor_operations=False,
        scenario_kwargs={
            "unit_start_locations": MJWPreConnectedUnitLocationsConfig(num_units=2, pool_seeds=(42000,)),
            "reset_settle_time": 0.0, "compile_reward_kernel": False,
        },
    )
    monkeypatch.setattr(recording, "make_env", lambda *args, **kwargs: env)
    written_lengths: list[int] = []

    def write_video(*, frames: list[np.ndarray], output_path: Path, fps: int) -> None:
        written_lengths.append(len(frames))
        output_path.write_bytes(b"encoded video")

    monkeypatch.setattr(live_recording, "_write_video_file", write_video)
    history = torch.zeros(2)

    def policy(observations: Mapping[str, torch.Tensor], starts: torch.Tensor) -> dict[str, torch.Tensor]:
        torch.testing.assert_close(starts, env.current_step == 0)
        history[starts] = 0.0
        history.add_(1.0)
        torch.testing.assert_close(history, env.current_step.to(dtype=torch.float32) + 1)
        return {key: torch.zeros(space.shape) for key, space in env.action_space.items()}

    try:
        record_policy(
            policy, "SwarmBots-WallEasy-v0", video_folder=tmp_path, device="cpu",
            num_episodes=5, max_parallel_episodes=2, width=160, height=120,
            env_kwargs={"autoreset_mode": AutoresetMode.NEXT_STEP},
        )
        assert len(list(tmp_path.glob("*.mp4"))) == 5
        assert sorted(written_lengths) == [2, 4, 4, 4, 4]
    finally:
        env.close()


@pytest.mark.integration
@pytest.mark.parametrize("mode", [AutoresetMode.SAME_STEP, AutoresetMode.NEXT_STEP])
def test_recording_encodes_decodable_complete_and_unstable_episodes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: AutoresetMode,
) -> None:
    from imageio_ffmpeg import read_frames

    env = recording.make_env(
        "SwarmBots-MoveToGoal-v0", num_envs=2, device="cpu", episode_length=3,
        autoreset_mode=mode, compile_tensor_operations=False, simulation_unstable_reward=-2.5,
        scenario_kwargs={
            "unit_start_locations": MJWPreConnectedUnitLocationsConfig(num_units=1, pool_seeds=(42000, 42001)),
            "reset_settle_time": 0.0, "compile_reward_kernel": False,
        },
    )
    monkeypatch.setattr(recording, "make_env", lambda *args, **kwargs: env)
    run_physics = env._run_physics
    first_step = True

    def inject_one_failure() -> None:
        nonlocal first_step
        run_physics()
        if first_step:
            env._qvel[0, 0] = float("nan")
            first_step = False

    def policy(observations: Mapping[str, torch.Tensor], starts: torch.Tensor) -> dict[str, torch.Tensor]:
        return {key: torch.zeros(space.shape) for key, space in env.action_space.items()}

    try:
        with patch.object(env, "_run_physics", inject_one_failure):
            record_policy(
                policy, "SwarmBots-MoveToGoal-v0", video_folder=tmp_path, num_episodes=3,
                max_parallel_episodes=2, device="cpu", width=160, height=120,
            )
        videos = list(tmp_path.glob("*.mp4"))
        assert len(videos) == 3
        unstable = [video for video in videos if "_unstable" in video.stem]
        assert len(unstable) == 1
        assert "ep_rew=-2.5000" in unstable[0].stem
        for video in videos:
            reader = read_frames(video)
            try:
                metadata = next(reader)
                frames = list(reader)
            finally:
                reader.close()
            assert metadata["size"] == (160, 120)
            assert len(frames) == (1 if video in unstable else 4)
            assert all(len(frame) == 120 * 160 * 3 for frame in frames)
            assert any(np.frombuffer(frame, dtype=np.uint8).var() > 0 for frame in frames)
    finally:
        env.close()


def test_record_command_requires_checkpoint_variant() -> None:
    with pytest.raises(SystemExit, match="2"):
        cli.main(["record", "SwarmBots-WallEasy-v0", "--checkpoint", "policy.pt"])


@pytest.mark.parametrize("exploration_noise", ["0.0", "0.4"])
def test_record_command_forwards_checkpoint_exploration_noise(
    exploration_noise: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    options: dict[str, Any] = {}

    def record(*args: Any, **kwargs: Any) -> Path:
        options.update(kwargs)
        return tmp_path

    monkeypatch.setattr("swarmbots.learn.record_checkpoint", record)
    cli.main([
        "record", "SwarmBots-WallEasy-v0", "--checkpoint", "policy.pt", "--variant", "matd3__deepset_critic",
        "--stochastic", "--exploration-noise", exploration_noise, "--device", "cpu", "--output", str(tmp_path),
    ])
    assert options["exploration_noise"] == float(exploration_noise)
    assert options["deterministic"] is False


def test_record_command_rejects_exploration_noise_for_custom_factories() -> None:
    with pytest.raises(SystemExit, match="2"):
        cli.main([
            "record", "SwarmBots-WallEasy-v0", "--policy", "unused:factory", "--exploration-noise", "0.4",
        ])


@pytest.mark.parametrize(("arguments", "expected"), [
    ([], None),
    (["--gsde-reset-episode"], GSDEEpisodeResetMode()),
    (["--gsde-reset-interval", "3"], GSDEIntervalResetMode(3)),
    (["--gsde-reset-probability", "0.25"], GSDEProbabilityResetMode(0.25)),
])
def test_record_command_selects_gsde_noise_schedule(
    arguments: list[str], expected: GSDEResetMode | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    options: dict[str, Any] = {}

    def record(*args: Any, **kwargs: Any) -> Path:
        options.update(kwargs)
        return tmp_path

    monkeypatch.setattr("swarmbots.learn.record_checkpoint", record)
    cli.main([
        "record", "SwarmBots-WallEasy-v0", "--checkpoint", "policy.pt", "--variant", "ppo",
        "--stochastic", "--device", "cpu", "--output", str(tmp_path), *arguments,
    ])
    assert options["gsde_reset_mode"] == expected
    assert options["deterministic"] is False


@pytest.mark.parametrize("arguments", [
    ["--gsde-reset-interval", "0"],
    ["--gsde-reset-interval", "-1"],
    ["--gsde-reset-probability", "0"],
    ["--gsde-reset-probability", "1"],
    ["--gsde-reset-probability", "nan"],
    ["--gsde-reset-probability", "inf"],
    ["--gsde-reset-episode", "--gsde-reset-interval", "3"],
])
def test_record_command_rejects_invalid_gsde_schedules(arguments: list[str]) -> None:
    with pytest.raises(SystemExit, match="2"):
        cli.main([
            "record", "SwarmBots-WallEasy-v0", "--checkpoint", "policy.pt", "--variant", "ppo", *arguments,
        ])


def test_record_command_leaves_custom_factory_noise_configuration_to_the_factory() -> None:
    with pytest.raises(SystemExit, match="2"):
        cli.main([
            "record", "SwarmBots-WallEasy-v0", "--policy", "unused:factory", "--gsde-reset-interval", "3",
        ])


def test_record_command_isolates_factory_module_initialization(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module = ModuleType("seeded_recording_policy")
    draws = []

    def import_policy(name: str) -> ModuleType:
        draws.append(torch.rand(2))
        return module

    def factory(**kwargs: Any) -> object:
        draws.append(torch.rand(2))
        return object()

    module.factory = factory
    monkeypatch.setattr(cli.importlib, "import_module", import_policy)
    monkeypatch.setattr(recording, "record_policy", lambda *args, **kwargs: tmp_path)
    state = torch.get_rng_state()
    cli.main(["record", "SwarmBots-Bridge-v0", "--policy", "seeded_recording_policy:factory",
              "--output", str(tmp_path), "--device", "cpu", "--seed", "11"])
    assert torch.equal(state, torch.get_rng_state())
    expected = torch.rand(2, generator=torch.Generator().manual_seed(11))
    torch.testing.assert_close(draws[0], expected)
    torch.testing.assert_close(draws[1], expected)


def test_record_command_loads_custom_factory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module = ModuleType("recording_test_policy")
    factory_options: dict[str, Any] = {}
    calls: list[dict[str, Any]] = []

    def factory(**kwargs: Any) -> object:
        factory_options.update(kwargs)
        return "custom-policy"

    def record(policy: object, benchmark_id: str, **kwargs: Any) -> Path:
        assert policy == "custom-policy"
        assert benchmark_id == "SwarmBots-Bridge-v0"
        calls.append(kwargs)
        return tmp_path

    module.factory = factory
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(recording, "record_policy", record)
    cli.main(
        [
            "record",
            "SwarmBots-Bridge-v0",
            "--policy",
            "recording_test_policy:factory",
            "--output",
            str(tmp_path),
            "--device",
            "cpu",
            "--episodes",
            "3",
            "--parallel",
            "2",
            "--stochastic",
            "--camera",
            "side",
            "--scenario-kwargs",
            '{"reset_settle_time": 0}',
        ]
    )
    assert factory_options == {
        "benchmark_id": "SwarmBots-Bridge-v0",
        "device": torch.device("cpu"),
        "seed": 1_000,
        "deterministic": False,
    }
    assert calls[0]["num_episodes"] == 3
    assert calls[0]["max_parallel_episodes"] == 2
    assert calls[0]["camera"] == "side"
    assert calls[0]["scenario_kwargs"] == {"reset_settle_time": 0}


def test_checkpoint_mismatch_closes_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import swarmbots.learn.checkpoint_recording as checkpoint_recording

    env = _RecordingEnv()
    monkeypatch.setattr(checkpoint_recording, "_make_policy_env", lambda *args, **kwargs: (env, torch.nn.Linear(2, 1)))
    checkpoint_path = tmp_path / "wrong-architecture.pt"
    torch.save({"policy_state_dict": {"other.weight": torch.zeros(1)}}, checkpoint_path)
    with pytest.raises(RuntimeError, match="Missing key"):
        record_checkpoint(checkpoint_path, "SwarmBots-WallEasy-v0", "mat_qcx", video_folder=tmp_path)
    assert env.closed


@pytest.fixture
def single_torch_thread() -> Iterator[None]:
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def checkpoint_construction_options() -> dict[str, Any]:
    return {
        "device": "cpu",
        "episode_length": 4,
        "scenario_kwargs": {
            "unit_start_locations": MJWPreConnectedUnitLocationsConfig(
                num_units=2,
                pool_seeds=(42000,),
                max_radius=1.5,
                z_pos=0.5,
            ),
            "compile_reward_kernel": False,
            "reset_settle_time": 0,
        },
        "env_kwargs": {"compile_tensor_operations": False},
        "policy_kwargs": {
            "enc_d_model": 32, "dec_d_model": 16,
            "baseline_critic_hidden_dims": (32, 32),
            "baseline_critic_element_hidden_dims": (32, 32),
        },
    }


def _checkpoint_algorithm_options(variant: str) -> dict[str, int | float]:
    if variant in {"tmasac__lstm", "tmasac__slstm"}:
        return {"batch_size": 2, "learning_steps": 3, "temporal_state_store_interval": 1, "replay_exposure": 3.0}
    if variant.startswith(("tmasac", "masac", "tmatd3", "matd3", "maddpg")):
        return {"batch_size": 2}
    return {}


@pytest.mark.integration
@pytest.mark.parametrize("source", ["override", "checkpoint"])
@pytest.mark.parametrize("exploration_noise", [-0.1, float("nan"), float("inf")])
def test_invalid_recording_exploration_noise_closes_environment(
    source: str,
    exploration_noise: float,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    single_torch_thread: None,
    checkpoint_construction_options: dict[str, Any],
) -> None:
    import swarmbots.learn.checkpoint_recording as checkpoint_recording

    checkpoint_path = tmp_path / "model.pt"
    torch.save({"policy_hyper_parameters": {"exploration_noise": exploration_noise}}, checkpoint_path)
    original_make_policy_env = checkpoint_recording._make_policy_env
    closed: list[Any] = []

    def make_policy_env(*args: Any, **kwargs: Any) -> tuple[Any, Any]:
        env, policy = original_make_policy_env(*args, **kwargs)
        original_close = env.close

        def close() -> None:
            closed.append(env)
            original_close()

        monkeypatch.setattr(env, "close", close)
        return env, policy

    monkeypatch.setattr(checkpoint_recording, "_make_policy_env", make_policy_env)
    with pytest.raises(ValueError, match="exploration_noise must be finite and nonnegative"):
        record_checkpoint(
            checkpoint_path, "SwarmBots-WallEasy-v0", "matd3__deepset_critic", video_folder=tmp_path,
            exploration_noise=exploration_noise if source == "override" else None,
            **checkpoint_construction_options,
        )
    assert len(closed) == 1


@pytest.mark.integration
@pytest.mark.parametrize("variant", ["mat_ind", "tmasac__slstm", "tmatd3"])
def test_checkpoint_recording_reconstructs_joint_observation_embedding(
    variant: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    single_torch_thread: None, checkpoint_construction_options: dict[str, Any],
) -> None:
    import swarmbots.learn.checkpoint_recording as checkpoint_recording

    options = {**checkpoint_construction_options, "policy_kwargs": {
        **checkpoint_construction_options["policy_kwargs"], "mat_joint_obs_embedding": True,
        "rmat_actor_d_model": 32, "transition_model_d_model": 16, "transition_model_nhead": 2,
    }}
    trainer = make_training(
        "SwarmBots-PayloadPlane-v0", variant, num_envs=2,
        algorithm_kwargs=_checkpoint_algorithm_options(variant), **options,
    )
    checkpoint_path = tmp_path / "joint.pt"
    try:
        trainer.save(checkpoint_path)
        expected_policy = as_benchmark_policy(trainer)
        recorded = False

        def record(env: Any, policy: Any, **kwargs: Any) -> None:
            nonlocal recorded
            assert any(getattr(module, "joint_obs_embedding", False) for module in policy.policy.modules())
            torch.testing.assert_close(policy.policy.state_dict(), trainer.policy.state_dict(), rtol=0, atol=0)
            observations, _ = env.reset(seed=17)
            starts = torch.ones(2, dtype=torch.bool)
            expected_actions = expected_policy(observations, starts)
            actual_actions = policy(observations, starts)
            torch.testing.assert_close(actual_actions, expected_actions, rtol=0, atol=0)
            recorded = True

        monkeypatch.setattr(checkpoint_recording, "_record_episodes", record)
        record_checkpoint(checkpoint_path, "SwarmBots-PayloadPlane-v0", variant,
                          video_folder=tmp_path / "videos", num_episodes=2, **options)
        assert recorded
    finally:
        trainer.env.close()


def test_recording_rejects_exploration_noise_for_stochastic_policies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import swarmbots.learn.checkpoint_recording as checkpoint_recording

    env = _RecordingEnv()
    monkeypatch.setattr(checkpoint_recording, "_make_policy_env", lambda *args, **kwargs: (env, torch.nn.Linear(2, 1)))
    checkpoint_path = tmp_path / "model.pt"
    torch.save({}, checkpoint_path)
    with pytest.raises(ValueError, match="only supported for DDPG/TD3"):
        record_checkpoint(
            checkpoint_path, "SwarmBots-WallEasy-v0", "masac__deepset_critic", video_folder=tmp_path, exploration_noise=0.4,
        )
    assert env.closed


@pytest.mark.integration
@pytest.mark.parametrize("variant,recurrent", [("matd3__deepset_critic", False), ("tmatd3", False), ("matd3__deepset_critic", True), ("tmatd3", True)])
@pytest.mark.parametrize("exploration_noise", [0.0, 0.4])
@pytest.mark.parametrize("deterministic", [False, True])
def test_checkpoint_recording_preserves_custom_exploration_noise(
    variant: str,
    recurrent: bool,
    exploration_noise: float,
    deterministic: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    single_torch_thread: None,
    checkpoint_construction_options: dict[str, Any],
) -> None:
    import swarmbots.learn.checkpoint_recording as checkpoint_recording

    construction_options = dict(checkpoint_construction_options)
    construction_options["policy_kwargs"] = dict(construction_options["policy_kwargs"])
    construction_options["policy_kwargs"]["td3_recurrent_actor"] = recurrent
    algorithm_options = {
        "exploration_noise": exploration_noise, "learning_starts": 0,
        "batch_size": 2, "buffer_capacity_per_env": 16,
    }
    if recurrent:
        algorithm_options.update(burn_in_steps=1, learning_steps=3, temporal_state_store_interval=1, replay_exposure=3.0)
    trainer = make_training(
        "SwarmBots-WallEasy-v0", variant, num_envs=2, use_nop=False,
        algorithm_kwargs=algorithm_options,
        **construction_options,
    )
    checkpoint_path = tmp_path / "model.pt"
    try:
        trainer.save(checkpoint_path)
        checkpoint = torch.load(checkpoint_path, weights_only=False)
        # Recording must also restore inference settings when aligning compiled keys.
        checkpoint["policy_state_dict"] = {
            f"_orig_mod.{key}": value for key, value in checkpoint["policy_state_dict"].items()
        }
        torch.save(checkpoint, checkpoint_path)
        expected_policy = as_benchmark_policy(trainer, deterministic=deterministic)
        recorded = False

        def record(env: Any, policy: Any, **kwargs: Any) -> None:
            nonlocal recorded
            assert policy.policy.exploration_noise == exploration_noise
            assert policy.deterministic is deterministic
            observations, _ = env.reset(seed=17)
            starts = torch.ones(2, dtype=torch.bool)
            with patch("torch.randn_like", side_effect=torch.ones_like) as noise:
                expected_actions = expected_policy(observations, starts)
                actual_actions = policy(observations, starts)
            assert noise.call_count == (2 if exploration_noise > 0 and not deterministic else 0)
            for key in expected_actions:
                torch.testing.assert_close(actual_actions[key], expected_actions[key], rtol=0, atol=0)
            recorded = True

        monkeypatch.setattr(checkpoint_recording, "_record_episodes", record)
        record_checkpoint(
            checkpoint_path, "SwarmBots-WallEasy-v0", variant, video_folder=tmp_path / "videos",
            num_episodes=2, use_nop=False, deterministic=deterministic,
            **construction_options,
        )
        assert recorded
        assert trainer.policy.exploration_noise == exploration_noise
    finally:
        trainer.env.close()


@pytest.mark.integration
@pytest.mark.parametrize("exploration_noise", [None, 0.0, 0.4])
def test_checkpoint_recording_noise_overrides(
    exploration_noise: float | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    single_torch_thread: None,
    checkpoint_construction_options: dict[str, Any],
) -> None:
    import swarmbots.learn.checkpoint_recording as checkpoint_recording

    trainer = make_training(
        "SwarmBots-WallEasy-v0", "matd3__deepset_critic", num_envs=2,
        algorithm_kwargs={
            "exploration_noise": 0.7, "learning_starts": 0, "batch_size": 2, "buffer_capacity_per_env": 16,
        },
        **checkpoint_construction_options,
    )
    checkpoint_path = tmp_path / "model.pt"
    try:
        trainer.save(checkpoint_path)
        expected_noise = 0.7 if exploration_noise is None else exploration_noise
        trainer.policy.exploration_noise = expected_noise
        expected_policy = as_benchmark_policy(trainer, deterministic=False)
        recorded = False

        def record(env: Any, policy: Any, **kwargs: Any) -> None:
            nonlocal recorded
            assert policy.policy.exploration_noise == expected_noise
            observations, _ = env.reset(seed=17)
            starts = torch.ones(2, dtype=torch.bool)
            with patch("torch.randn_like", side_effect=torch.ones_like) as noise:
                expected_actions = expected_policy(observations, starts)
                actual_actions = policy(observations, starts)
            assert noise.call_count == (2 if expected_noise > 0 else 0)
            for key in expected_actions:
                torch.testing.assert_close(actual_actions[key], expected_actions[key], rtol=0, atol=0)
            recorded = True

        monkeypatch.setattr(checkpoint_recording, "_record_episodes", record)
        record_checkpoint(
            checkpoint_path, "SwarmBots-WallEasy-v0", "matd3__deepset_critic", video_folder=tmp_path / "videos",
            num_episodes=2, deterministic=False, exploration_noise=exploration_noise,
            **checkpoint_construction_options,
        )
        assert recorded
    finally:
        trainer.env.close()


@pytest.mark.integration
@pytest.mark.parametrize("variant", [
    "mat_qcx", "mat_ind__lstm", "tmasac__slstm", "matd3__deepset_critic", "tmatd3",
    "mappo__shared", "mat_ind__shared", "mat_qcx__shared",
])
@pytest.mark.parametrize("autoreset_mode", [AutoresetMode.SAME_STEP, AutoresetMode.NEXT_STEP])
def test_checkpoint_recording_restores_actor_and_normalization_and_writes_complete_episodes(
    variant: str,
    autoreset_mode: AutoresetMode,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    single_torch_thread: None,
    checkpoint_construction_options: dict[str, Any],
) -> None:
    import swarmbots.learn.checkpoint_recording as checkpoint_recording
    import swarmbots.mjw_env.mjw_live_recording as live_recording

    construction_options = checkpoint_construction_options
    trainer = make_training(
        "SwarmBots-WallEasy-v0", variant, num_envs=2,
        algorithm_kwargs=_checkpoint_algorithm_options(variant), **construction_options,
    )
    checkpoint_path = tmp_path / "model.pt"
    try:
        env = trainer.env
        while hasattr(env, "env"):
            if isinstance(env, TorchFeatureWiseObsNormWrapper) and env.obs_rms is not None:
                env.obs_rms.mean.fill_(0.5)
                env.obs_rms.var.fill_(2.0)
                env.obs_rms.count.fill_(100)
            env = env.env
        trainer.save(checkpoint_path)
        checkpoint = torch.load(checkpoint_path, weights_only=False)
        checkpoint["policy_state_dict"] = {
            f"_orig_mod.{key}": value for key, value in checkpoint["policy_state_dict"].items()
        }
        torch.save(checkpoint, checkpoint_path)
        expected_policy = as_benchmark_policy(trainer)
        policy_calls = 0
        original_record = checkpoint_recording._record_episodes

        def record(env: Any, policy: Any, **kwargs: Any) -> None:
            assert env.autoreset_mode is autoreset_mode

            def checked_policy(
                observations: Mapping[str, torch.Tensor], starts: torch.Tensor
            ) -> Mapping[str, torch.Tensor]:
                nonlocal policy_calls
                torch.testing.assert_close(starts, env.current_step == 0)
                expected_actions = expected_policy(observations, starts)
                actions = policy(observations, starts)
                for key in expected_actions:
                    torch.testing.assert_close(actions[key], expected_actions[key])
                policy_calls += 1
                return actions

            original_record(env, checked_policy, **kwargs)

        written_frames: list[list[np.ndarray]] = []

        def write_video(*, frames: list[np.ndarray], output_path: Path, fps: int) -> None:
            assert fps == 30
            written_frames.append(frames)
            output_path.write_bytes(b"encoded video")

        monkeypatch.setattr(checkpoint_recording, "_record_episodes", record)
        monkeypatch.setattr(live_recording, "_write_video_file", write_video)
        recording_options = {
            **construction_options,
            "env_kwargs": {**construction_options["env_kwargs"], "autoreset_mode": autoreset_mode.value},
        }
        output = record_checkpoint(
            checkpoint_path,
            "SwarmBots-WallEasy-v0",
            variant,
            video_folder=tmp_path / "videos",
            num_episodes=3,
            max_parallel_episodes=2,
            width=160,
            height=120,
            **recording_options,
        )
        assert len(list(output.glob("*.mp4"))) == 3
        assert policy_calls == 8
        assert len(written_frames) == 3
        for frames in written_frames:
            assert len(frames) == 5
            assert all(frame.shape == (120, 160, 3) for frame in frames)
    finally:
        trainer.env.close()
