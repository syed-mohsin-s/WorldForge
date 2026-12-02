"""Phase 2 integration tests — Reward, Validation Gates 1–5, PPO, Repair Loop.

Test matrix
-----------
* Gates 1–4 on all 3 golden scenes
* Gate 5 (PPO short run) end-to-end
* Self-healing loop with injected broken reward, markdown fence parsing, and AST sandbox security
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import mujoco
import numpy as np
import pytest

from src.compiler.base_env import WorldForgeEnv
from src.compiler.generated_reward import compute_reward
from src.schema.scene_graph import SceneGraph
from src.validation.gates import ValidationSuite
from src.validation.repair_loop import (
    CostTracker,
    _compile_safe_reward_fn,
    run_self_healing_loop,
)

SCENE_DIR = Path(__file__).resolve().parents[1] / "configs" / "scenes"

GOLDEN_SCENES = [
    "scene1_pick_place.json",
    "scene2_push_obstacle.json",
    "scene3_articulated_drawer.json",
]


def _load_scene(name: str) -> SceneGraph:
    path = SCENE_DIR / name
    with open(path) as f:
        data = json.load(f)
    return SceneGraph(**data)


class TestDenseReward:
    """Verify the multi-stage reward functions are well-behaved."""

    @pytest.mark.parametrize("scene_file", GOLDEN_SCENES)
    def test_reward_returns_finite(self, scene_file: str) -> None:
        scene = _load_scene(scene_file)
        env = WorldForgeEnv(scene, reward_fn=compute_reward, render_mode=None)
        env.reset(seed=42)
        for _ in range(50):
            action = env.action_space.sample()
            _, reward, terminated, _, info = env.step(action)
            assert math.isfinite(reward), f"Non-finite reward: {reward}"
            if terminated:
                env.reset()
        env.close()

    @pytest.mark.parametrize("scene_file", GOLDEN_SCENES)
    def test_reward_has_variance(self, scene_file: str) -> None:
        """Dense reward must not be constant across random actions."""
        scene = _load_scene(scene_file)
        env = WorldForgeEnv(scene, reward_fn=compute_reward, render_mode=None)
        env.reset(seed=42)
        rewards = []
        for _ in range(100):
            action = env.action_space.sample()
            _, reward, terminated, _, _ = env.step(action)
            rewards.append(reward)
            if terminated:
                env.reset()
        env.close()
        assert np.std(rewards) > 1e-4, f"Reward std too low: {np.std(rewards)}"


class TestGate1Stability:
    @pytest.mark.parametrize("scene_file", GOLDEN_SCENES)
    def test_gate1_passes(self, scene_file: str) -> None:
        scene = _load_scene(scene_file)
        suite = ValidationSuite(scene)
        result = suite._gate_1()
        assert result["passed"], f"Gate 1 failed: {result}"


class TestGate2StaticEquilibrium:
    @pytest.mark.parametrize("scene_file", GOLDEN_SCENES)
    def test_gate2_passes(self, scene_file: str) -> None:
        scene = _load_scene(scene_file)
        suite = ValidationSuite(scene)
        result = suite._gate_2()
        assert result["passed"], f"Gate 2 failed: {result}"

    def test_gate2_checks_manipulated_free_object(self) -> None:
        """Gate 2 must check free-joint manipulated objects (not skip them into an empty resting_ids list)."""
        scene = _load_scene("scene1_pick_place.json")
        # Drop red_cube from z=2.0m so it is still falling after the 25-step (0.5s) settle phase
        floating = scene.model_copy(deep=True)
        for obj in floating.objects:
            if obj.id == "red_cube":
                obj.position = (obj.position[0], obj.position[1], 2.0)
        suite = ValidationSuite(floating)
        result = suite._gate_2()
        assert not result["passed"]
        assert "red_cube" in result["reason"]


class TestGate3RewardVariance:
    @pytest.mark.parametrize("scene_file", GOLDEN_SCENES)
    def test_gate3_passes(self, scene_file: str) -> None:
        scene = _load_scene(scene_file)
        suite = ValidationSuite(scene)
        result = suite._gate_3()
        assert result["passed"], f"Gate 3 failed: {result}"
        assert result["reward_std"] > 1e-4
        assert "mean_step_random_return" in result


class TestGate4WaypointOracle:
    @pytest.mark.parametrize("scene_file", GOLDEN_SCENES)
    def test_gate4_passes(self, scene_file: str) -> None:
        scene = _load_scene(scene_file)
        suite = ValidationSuite(scene)
        g3 = suite._gate_3()
        assert g3["passed"], f"Gate 3 prerequisite failed: {g3}"
        result = suite._gate_4()
        assert result["passed"], f"Gate 4 failed: {result}"
        assert result["total_reward"] == result["total_return"]
        assert result["total_return"] > 0.0


class TestGate5PPO:
    def test_gate5_ppo_runs_and_beats_random(self) -> None:
        """PPO short run on scene1 — must beat random baseline."""
        from src.validation.ppo_runner import train_and_evaluate_ppo

        scene = _load_scene("scene1_pick_place.json")

        suite = ValidationSuite(scene)
        g3 = suite._gate_3()
        assert g3["passed"]
        random_return = g3["mean_random_return"]

        result = train_and_evaluate_ppo(
            scene,
            total_timesteps=8192,
            n_envs=4,
        )

        assert result.eval_mean_return > random_return, (
            f"PPO return {result.eval_mean_return:.2f} does not beat "
            f"random {random_return:.2f}"
        )
        assert len(result.learning_curve) > 0, "No learning curve data"

    def test_gate5_exports_rendered_frame(self) -> None:
        """Verify render_camera produces a valid numpy array."""
        scene = _load_scene("scene1_pick_place.json")
        env = WorldForgeEnv(scene, render_mode="rgb_array")
        env.reset(seed=42)
        env.step(env.action_space.sample())
        frame = env.render_camera()
        assert isinstance(frame, np.ndarray)
        assert frame.ndim == 3
        assert frame.shape[2] == 3
        assert frame.shape[0] > 0 and frame.shape[1] > 0
        env.close()


class TestRepairLoop:
    def test_cost_tracker_basics(self) -> None:
        ct = CostTracker(pricing_tier="standard")
        ct.log_api_call(1_000_000, 500_000, purpose="test")
        ct.log_compute(100.0)
        cost = ct.total_cost_usd
        expected = 1.25 + 2.125 + 0.003942
        assert abs(cost - expected) < 0.01, f"Cost {cost} != expected {expected}"

    def test_cost_tracker_contributor_tier(self) -> None:
        ct = CostTracker(pricing_tier="contributor")
        ct.log_api_call(1_000_000, 1_000_000, purpose="test")
        cost = ct.total_cost_usd
        expected = 0.10 + 0.20
        assert abs(cost - expected) < 0.01

    def test_compile_safe_reward_strips_markdown_and_blocks_rce(self) -> None:
        fenced_reply = (
            "Here is the patched reward:\n"
            "```python\n"
            "def compute_reward(model, data, scene):\n"
            "    d = float(np.linalg.norm(data.mocap_pos[0]))\n"
            "    return 1.0 - math.tanh(d), d < 0.05, {'d': d}\n"
            "```\n"
        )
        fn, clean_src = _compile_safe_reward_fn(fenced_reply)
        assert callable(fn)
        assert "```" not in clean_src

        # Reject imports, open(), and dunder attribute access
        for malicious in [
            "import os\ndef compute_reward(model, data, scene): return 0.0, False, {}",
            "def compute_reward(model, data, scene):\n    open('/tmp/pwn', 'w').write('x')\n    return 0.0, False, {}",
            "def compute_reward(model, data, scene):\n    x = ().__class__.__base__.__subclasses__()\n    return 0.0, False, {}",
        ]:
            with pytest.raises(ValueError):
                _compile_safe_reward_fn(malicious)

    def test_self_healing_catches_broken_reward(self) -> None:
        """Inject a constant-zero reward (fails Gate 3), verify auto-repair and zero offline tokens."""
        scene = _load_scene("scene1_pick_place.json")

        def broken_reward(model, data, sg):
            return 0.0, False, {}

        result = run_self_healing_loop(
            scene,
            max_tries=4,
            use_live_llm=False,
            reward_fn_override=broken_reward,
            run_gate5=False,
            verbose=False,
        )

        assert result.success
        assert result.attempts >= 2
        assert len(result.repairs_applied) >= 1
        assert result.cost_tracker.total_input_tokens == 0
        assert result.cost_tracker.total_output_tokens == 0

    def test_healthy_scene_passes_without_repair(self) -> None:
        """A valid scene should pass on attempt 1 with no repairs."""
        scene = _load_scene("scene1_pick_place.json")
        result = run_self_healing_loop(
            scene,
            max_tries=4,
            use_live_llm=False,
            run_gate5=False,
            verbose=False,
        )
        assert result.success
        assert result.attempts == 1
        assert len(result.repairs_applied) == 0

    def test_sandbox_allows_str_and_value_error_and_blocks_builtins_and_timeout(self) -> None:
        """Verify str() & ValueError/ZeroDivisionError smoke checks work, builtins name is blocked, and _TimeoutRewardWrapper latches."""
        import time
        from src.validation.repair_loop import _TimeoutRewardWrapper

        fn, _ = _compile_safe_reward_fn(
            "def compute_reward(model, data, scene):\n"
            "    tag = str(scene.task.task_type)\n"
            "    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'red_cube')\n"
            "    # Trigger ValueError in subprocess dummy check (where qpos is zeros) without using ast.Raise\n"
            "    _dom = math.acos(2.0) if float(np.linalg.norm(data.qpos[:2])) == 0.0 else 0.0\n"
            "    d = float(np.linalg.norm(data.xpos[bid] - data.site_xpos[0])) + _dom\n"
            "    return 1.0 / max(d, 1e-3), False, {'tag': tag}\n"
        )
        assert callable(fn)

        with pytest.raises(ValueError):
            _compile_safe_reward_fn(
                "def compute_reward(model, data, scene):\n"
                "    return float(bool(builtins)), False, {}\n"
            )

        def _slow_fn(m, d, s):
            time.sleep(0.25)
            return 1.0, False, {}

        wrapped = _TimeoutRewardWrapper(_slow_fn, timeout=0.05)
        r1, t1, info1 = wrapped(None, None, None)
        assert r1 == -1.0 and t1 is False and info1.get("timeout") is True
        r2, t2, info2 = wrapped(None, None, None)
        assert r2 == -1.0 and t2 is False and info2.get("timeout") is True

    def test_repair_loop_handles_gate4_and_emits_attempt_events(self) -> None:
        """Verify Gate 4 failure triggers repair/restoration and invokes on_attempt_event."""
        import mujoco as _mj
        scene = _load_scene("scene1_pick_place.json")
        events: list[dict] = []

        # High-variance step noise driven by moving arm state so Gate 3 passes,
        # while staying near -5.0/step with terminated=False so Gate 4 fails.
        def _non_solvable_reward(model, data, sg):
            sid = _mj.mj_name2id(model, _mj.mjtObj.mjOBJ_SITE, "ee_site")
            p = data.site_xpos[sid] if sid >= 0 else data.qpos[:3]
            d = float(np.linalg.norm(p))
            return -5.0 + 0.5 * math.sin(d * 20.0 + float(data.qpos[0]) * 10.0), False, {}

        result = run_self_healing_loop(
            scene,
            max_tries=4,
            use_live_llm=False,
            reward_fn_override=_non_solvable_reward,
            run_gate5=False,
            pricing_tier="contributor",
            on_attempt_event=events.append,
        )
        assert result.success
        assert result.attempts >= 2
        assert result.cost_tracker.pricing_tier == "contributor"
        assert len(events) >= 1 and events[0]["failed_gate"] == 4


class TestFullSuiteGates1to4:
    @pytest.mark.parametrize("scene_file", GOLDEN_SCENES)
    def test_gates_1_through_4_pass(self, scene_file: str) -> None:
        scene = _load_scene(scene_file)
        suite = ValidationSuite(scene, verbose=False)
        report = suite.run_all(run_gate5=False)
        assert report.passed, (
            f"Validation failed at gate {report.failed_gate}: "
            f"{report.diagnostics}"
        )
