"""WorldForge Phase 5 Test Suite.

Tests:
1. Baseten integration and hard-enforced model string ("meta-models/muse-spark-open-1026").
2. MuseSparkReasoner live reasoning parsing & deterministic offline fallback (with zero phantom tokens).
3. Complete 8-stage pipeline execution (run_worldforge_pipeline).
4. FastAPI endpoints (/api/status, /api/scenes, /api/run, /api/upload-video, /api/export)
   plus security hardening (CORS, upload extension filtering, path traversal protection).
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api.server import app
from src.perception.lift_3d import LiftedObject, LiftedSceneGeometry
from src.perception.spark_reasoner import BASETEN_MODEL, MuseSparkReasoner
from src.pipeline import run_worldforge_pipeline
from src.schema.scene_graph import CameraSpec, SceneGraph

client = TestClient(app)


def test_baseten_model_string_enforced():
    """Verify that the exact hackathon model string is hard-coded and configured."""
    assert BASETEN_MODEL == "meta-models/muse-spark-open-1026"
    reasoner = MuseSparkReasoner(provider="local")
    assert reasoner.provider == "local"


def test_muse_spark_reasoner_offline_synthesis():
    """Verify deterministic fallback produces a valid SceneGraph with zero phantom API tokens."""
    geom = LiftedSceneGeometry(
        scene_id="test_offline_scene",
        table_z=0.0,
        camera=CameraSpec(pos=(0.6, 0.0, 0.5), lookat=(0.0, 0.0, 0.0)),
        objects=[
            LiftedObject(
                id="cube_1",
                label="red cube",
                primitive="box",
                size=[0.025, 0.025, 0.025],
                position=(0.0, 0.0, 0.026),
                quaternion=(1, 0, 0, 0),
                joint_type="free",
                joint_axis=(0, 0, 1),
                joint_range=None,
                joint_damping=0.5,
                is_static=False,
                is_prior_guess=False,
                parent_id=None,
            )
        ],
    )

    reasoner = MuseSparkReasoner(provider="local")
    sg = reasoner.synthesize_scene_graph(geom)

    assert isinstance(sg, SceneGraph)
    assert sg.scene_id == "test_offline_scene"
    assert len(sg.objects) == 1
    assert sg.objects[0].id == "cube_1"
    assert len(sg.task.waypoints) > 0
    assert "Analyzing 3D scene" in reasoner.last_reasoning_trace
    assert reasoner.cost_tracker.total_input_tokens == 0
    assert reasoner.cost_tracker.total_output_tokens == 0


def test_run_worldforge_pipeline_scene1():
    """Execute the full 8-stage pipeline on Scene 1 in quick_ppo mode."""
    events_received: list[dict] = []

    result = run_worldforge_pipeline(
        scene_id="scene1_pick_place",
        inject_fault=False,
        provider="local",
        quick_ppo=True,
        on_stage_event=lambda ev: events_received.append(ev),
    )

    stage_numbers = [e.get("stage") for e in events_received if isinstance(e.get("stage"), int)]
    for stage_num in range(1, 9):
        assert stage_num in stage_numbers

    assert result["scene_id"] == "scene1_pick_place"
    assert result["total_duration_s"] > 0
    assert "scene_graph" in result
    assert "mjcf_xml" in result
    assert "reward_code" in result
    assert result["render_diff"]["mean_iou"] >= 0.75
    assert result["gate_results"]["5"]["oracle_return"] > 0.0
    assert result["cost_telemetry"]["input_tokens"] == 0
    assert result["cost_telemetry"]["output_tokens"] == 0
    assert len(result["ppo_results"]["learning_curve"]) > 0


def test_pipeline_with_fault_injection_demonstrates_self_healing():
    """Verify that when inject_fault=True, self-healing diagnoses and patches the reward."""
    events: list[dict] = []
    result = run_worldforge_pipeline(
        scene_id="scene1_pick_place",
        inject_fault=True,
        provider="local",
        quick_ppo=True,
        on_stage_event=lambda ev: events.append(ev),
    )

    assert result["repair_attempts"] >= 2
    assert result["self_healing_applied"] is True
    assert "--- generated_reward.py" in result["repair_diff"]


def test_api_status():
    resp = client.get("/api/status")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "online"
    assert data["engine"] == "MuJoCo 3.17.0"
    assert "baseten" in data
    assert data["baseten"]["model"] == "meta-models/muse-spark-open-1026"


def test_api_scenes():
    resp = client.get("/api/scenes")
    assert resp.status_code == 200
    scenes = resp.json()
    assert len(scenes) >= 3
    file_ids = [s["file_id"] for s in scenes]
    assert "scene1_pick_place" in file_ids
    assert "scene2_push_obstacle" in file_ids
    assert "scene3_articulated_drawer" in file_ids


def test_api_scene_preview():
    resp = client.get("/api/scene-preview/scene2_push_obstacle")
    assert resp.status_code == 200
    data = resp.json()
    assert data["scene_id"] == "scene2_push_obstacle"


def test_api_get_scene_details():
    resp = client.get("/api/scenes/scene1_pick_place")
    assert resp.status_code == 200
    sg_data = resp.json()
    assert sg_data["scene_id"] == "pick_place_cube"


def test_api_rejects_path_traversal():
    resp = client.get("/api/scenes/..%2F..%2Ffrontend%2Fpackage")
    assert resp.status_code in (400, 404)
    resp_run = client.post("/api/run", json={"scene_id": "../../frontend/package", "provider": "local"})
    assert resp_run.status_code in (400, 404)


def test_api_cors_blocks_untrusted_origin_reflection():
    resp = client.options(
        "/api/status",
        headers={
            "Origin": "http://evil.example",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert resp.headers.get("access-control-allow-origin") != "http://evil.example"
    assert resp.headers.get("access-control-allow-credentials") != "true"


def test_api_upload_video_and_reject_html():
    dummy_video_bytes = b"fake mp4 video bytes for testing"
    resp = client.post(
        "/api/upload-video",
        files={"file": ("test_tabletop.mp4", io.BytesIO(dummy_video_bytes), "video/mp4")},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "success"
    assert data["filename"] == "test_tabletop.mp4"

    # Reject .html uploads
    bad_resp = client.post(
        "/api/upload-video",
        files={"file": ("exploit.html", io.BytesIO(b"<script>alert(1)</script>"), "text/html")},
    )
    assert bad_resp.status_code == 400


def test_api_export_contains_gymnasium_env():
    resp = client.get("/api/export/scene1_pick_place")
    assert resp.status_code == 200
    zf = zipfile.ZipFile(io.BytesIO(resp.content))
    runner_src = zf.read("scene1_pick_place/run_standalone.py").decode("utf-8")
    assert "import gymnasium as gym" in runner_src
    assert "class WorldForgeStandaloneEnv(gym.Env):" in runner_src
    assert "env.reset(" in runner_src
    assert "env.step(" in runner_src


def test_api_run_pipeline():
    payload = {
        "scene_id": "scene1_pick_place",
        "inject_fault": False,
        "provider": "local",
        "quick_ppo": True,
    }
    resp = client.post("/api/run", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["scene_id"] == "scene1_pick_place"


def test_api_sim_endpoints():
    resp = client.post("/api/sim/reset", json={"scene_id": "scene1_pick_place"})
    assert resp.status_code == 200
    st = resp.json()
    assert st["step"] == 0
    assert "red_cube" in st["objectPositions"]

    resp = client.post(
        "/api/sim/step",
        json={"scene_id": "scene1_pick_place", "action": [0.0, 0.0, -0.5, 1.0]},
    )
    assert resp.status_code == 200
    assert resp.json()["step"] == 1

    resp = client.post("/api/sim/oracle-step", json={"scene_id": "scene1_pick_place"})
    assert resp.status_code == 200
    assert resp.json()["step"] == 2

    resp = client.get("/api/sim/trajectory?scene_id=scene1_pick_place&max_steps=10")
    assert resp.status_code == 200
    assert len(resp.json()) == 10


def test_multi_stack_reasoner_prompt_driven():
    """Verify prompt-driven 3-object footprint sorting and multi_stack trajectory synthesis without hardcoded scene configs."""
    geom = LiftedSceneGeometry(
        scene_id="custom_3_particles",
        table_z=0.0,
        camera=CameraSpec(pos=(0.55, -0.55, 0.72), lookat=(0.0, 0.0, 0.06)),
        objects=[
            LiftedObject(id="particle_0", label="small blue cube", primitive="box", size=[0.018, 0.018, 0.018], position=(-0.12, -0.04, 0.019)),
            LiftedObject(id="particle_1", label="wide wooden base", primitive="box", size=[0.036, 0.036, 0.020], position=(0.0, 0.08, 0.021)),
            LiftedObject(id="particle_2", label="medium red block", primitive="box", size=[0.026, 0.026, 0.020], position=(0.12, -0.04, 0.021)),
        ],
    )
    reasoner = MuseSparkReasoner(provider="local")
    synth = reasoner.synthesize_scene_graph(
        geom,
        user_prompt="Stack the 3 particles from widest base to smallest top by understanding their geometry and stability",
    )
    assert synth.task.task_type == "multi_stack"
    assert synth.task.stack_order == ["particle_1", "particle_2", "particle_0"]
    assert "Center-of-Mass stability" in reasoner.last_reasoning_trace
    assert len(synth.task.waypoints) == 16


def test_multi_stack_color_order_and_prompt_extraction():
    """Verify SAM color prompt extraction and relative 'X on top of Y' stacking order."""
    from src.perception.sam_tracker import extract_prompts_from_user_intent

    prompt = "stack the object one by one gray on top of green and then white on top of grey with stability"
    sam_prompts = extract_prompts_from_user_intent(prompt, ["red cube", "coaster"], is_stack_intent=True)
    assert sam_prompts == ["gray object", "green object", "white object"]

    geom = LiftedSceneGeometry(
        scene_id="real_video_stack",
        table_z=0.0,
        camera=CameraSpec(pos=(0.6, -0.6, 0.8), lookat=(0.0, 0.0, 0.05)),
        objects=[
            LiftedObject(
                id="gray_object",
                label="gray object",
                primitive="box",
                size=[0.0276, 0.0276, 0.02],
                position=(-0.0135, 0.0089, 0.021),
                rgba=(0.52, 0.5, 0.48, 1.0),
            ),
            LiftedObject(
                id="green_object",
                label="green object",
                primitive="box",
                size=[0.028, 0.028, 0.02],
                position=(0.0928, 0.0073, 0.021),
                rgba=(0.46, 0.78, 0.56, 1.0),
            ),
            LiftedObject(
                id="white_object",
                label="white object",
                primitive="box",
                size=[0.0238, 0.0238, 0.02],
                position=(-0.1085, 0.007, 0.021),
                rgba=(0.92, 0.9, 0.9, 1.0),
            ),
        ],
    )
    reasoner = MuseSparkReasoner(provider="local")
    synth = reasoner.synthesize_scene_graph(geom, user_prompt=prompt)
    assert synth.task.task_type == "multi_stack"
    assert synth.task.stack_order == ["green_object", "gray_object", "white_object"]
    assert synth.task.manipulated_object_id == "white_object"
    assert len(synth.task.waypoints) == 16
    assert synth.objects[0].rgba == (0.52, 0.5, 0.48, 1.0)
    assert synth.objects[1].rgba == (0.46, 0.78, 0.56, 1.0)
    assert synth.objects[2].rgba == (0.92, 0.9, 0.9, 1.0)


def test_hardened_sandbox_blocks_np_pickle_and_format_leak():
    """Verify AST + proxy + subprocess sandbox blocks np.load/savetxt pickle RCE and str.format __globals__ leaks."""
    import pytest
    from src.validation.repair_loop import _build_scrubbed_proxies, _compile_safe_reward_fn

    with pytest.raises(ValueError):
        _compile_safe_reward_fn(
            "def compute_reward(model, data, scene):\n"
            "    np.savetxt('/tmp/x', np.array([1]))\n"
            "    np.load('/tmp/x', allow_pickle=True)\n"
            "    return 0.0, False, {}\n"
        )

    with pytest.raises(ValueError):
        _compile_safe_reward_fn(
            "def compute_reward(model, data, scene):\n"
            "    s = '{0.__globals__[os].environ}'.format(np.linalg.norm)\n"
            "    return 0.0, False, {'s': s}\n"
        )

    _, safe_np, _ = _build_scrubbed_proxies()
    assert "os" not in safe_np.linalg.norm.__globals__
    assert not hasattr(safe_np, "load")
    assert not hasattr(safe_np, "savetxt")


def test_video_path_confinement_rejects_etc_passwd():
    """Verify validate_safe_video_path rejects /etc/passwd and non-video extensions."""
    import pytest
    from src.pipeline import validate_safe_video_path

    with pytest.raises(ValueError):
        validate_safe_video_path("/etc/passwd")

    with pytest.raises(ValueError):
        validate_safe_video_path("../../etc/passwd.mp4")


def test_baseten_multistack_cylinder_no_index_error():
    """Verify _call_baseten_api formats non-box multi_stack objects without IndexError."""
    import json as _json
    from types import SimpleNamespace
    from unittest.mock import MagicMock, patch

    geom = LiftedSceneGeometry(
        scene_id="cyl_stack",
        table_z=0.0,
        camera=CameraSpec(pos=(0.6, -0.6, 0.8), lookat=(0.0, 0.0, 0.05)),
        objects=[
            LiftedObject(id="cyl_0", label="wide cylinder", primitive="cylinder", size=[0.03, 0.02], position=(0.08, 0.0, 0.021)),
            LiftedObject(id="box_1", label="small box", primitive="box", size=[0.02, 0.02, 0.02], position=(-0.08, 0.0, 0.021)),
        ],
    )
    reasoner = MuseSparkReasoner(provider="baseten", baseten_api_key="test-key")
    local_sg = reasoner._synthesize_local(geom, "stack small box on wide cylinder", "multi_stack")
    fake_chunk = SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(reasoning_content="CoM OK", content=_json.dumps(local_sg.model_dump())))]
    )
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = [fake_chunk]
    with patch("openai.OpenAI", return_value=mock_client):
        out = reasoner.synthesize_scene_graph(geom, user_prompt="stack small box on wide cylinder")
    assert out.task.task_type == "multi_stack"
    assert "D6.0x4.0cm" in reasoner.last_reasoning_trace


def test_pipeline_emits_enriched_sse_and_persists_repaired_reward():
    """Verify Stage 1-8 SSE events include expected frontend fields and Stage 7 writes repaired reward_code.py."""
    events: list[dict] = []
    result = run_worldforge_pipeline(
        scene_id="scene1_pick_place",
        inject_fault=True,
        provider="local",
        quick_ppo=True,
        on_stage_event=events.append,
    )
    assert result["repair_attempts"] >= 2
    assert any(e.get("stage") == 4 and "scene_graph" in e for e in events)
    assert any(e.get("stage") == 5 and "mjcf_xml" in e for e in events)
    assert any(e.get("stage") == 6 and "reward_code" in e for e in events)
    assert any(e.get("stage") == 7 and e.get("status") == "self_healing" and e.get("repair_diff") for e in events)
    assert any(e.get("stage") == 8 and "mean_iou" in e and "per_object_iou" in e for e in events)
    saved_reward = (Path(__file__).resolve().parents[1] / "outputs" / "scene1_pick_place" / "reward_code.py").read_text(encoding="utf-8")
    assert "def compute_reward" in saved_reward
    assert result["cost_telemetry"]["pricing_tier"] == "contributor"
    assert "initial_mean_iou" in result["render_diff"]


def test_pipeline_preserves_llm_waypoints_without_overwriting():
    """Verify _ground_reconstructed_scene_graph retains Stage 3 LLM-refined waypoints."""
    from src.pipeline import _ground_reconstructed_scene_graph, _load_golden_scene

    ref_sg, _ = _load_golden_scene("scene1_pick_place")
    custom_sg = ref_sg.model_copy(deep=True)
    custom_wps = [(0.15, 0.0, 0.19, 1.0), (0.15, 0.0, 0.052, -1.0)]
    custom_sg.task.waypoints = custom_wps
    reasoner = MuseSparkReasoner(provider="local")
    grounded = _ground_reconstructed_scene_graph(custom_sg, ref_sg, reasoner, task_prompt=None)
    assert grounded.task.waypoints == custom_wps


def test_modal_cloud_repair_forwards_live_llm_and_avoids_double_cost(monkeypatch):
    """Verify ModalSandboxRunner._run_repair_cloud forwards use_live_llm & repaired_reward_code without double-counting."""
    import json as _json
    from unittest.mock import MagicMock
    from src.sandbox.modal_executor import ModalSandboxRunner
    from src.validation.repair_loop import CostTracker

    with open(Path(__file__).resolve().parents[1] / "configs" / "scenes" / "scene1_pick_place.json") as f:
        sg = SceneGraph.model_validate(_json.load(f))

    payload = {
        "success": True,
        "attempts": 2,
        "repairs_applied": ["Attempt 1: Live Baseten Muse Spark AST-patched reward for gate 3"],
        "repair_diff": "--- a\n+++ b\n",
        "repaired_reward_code": "def compute_reward(model, data, scene):\n    return float(np.linalg.norm(data.site_xpos[0])), False, {}\n",
        "passed": True,
        "failed_gate": None,
        "gate_results": {"1": {"passed": True}, "2": {"passed": True}, "3": {"passed": True, "mean_random_return": 1.0}, "4": {"passed": True, "total_reward": 20.0}},
        "diagnostics": "",
        "cost": {"in": 100, "out": 50, "cpu": 1.5, "call_log": [{"model": "meta-models/muse-spark-open-1026", "input_tokens": 100, "output_tokens": 50, "purpose": "llm_repair_gate_3"}]},
    }
    mock_proc = MagicMock()
    mock_proc.returncode = 0
    mock_proc.stdout.read.return_value = _json.dumps(payload) + "\n"
    mock_sb = MagicMock()
    mock_sb.exec.return_value = mock_proc

    monkeypatch.setenv("MODAL_TOKEN_ID", "tok_test")
    monkeypatch.setenv("BASETEN_API_KEY", "baseten_test")
    tracker = CostTracker(pricing_tier="contributor")
    runner = ModalSandboxRunner(cost_tracker=tracker)
    runner._create_modal_sandbox = MagicMock(return_value=mock_sb)

    res = runner.run_repair(sg, max_tries=4, use_live_llm=True)
    assert res.success
    assert "use_live_llm=True" in mock_sb.exec.call_args[0][2]
    assert "def compute_reward" in res.repaired_reward_code
    assert callable(res.repaired_reward_fn)
    assert tracker.total_input_tokens == 100
    assert tracker.total_output_tokens == 50
    assert len(tracker.call_log) == 1


def test_preset_scene3_falls_back_to_sim_seg_when_sam_endpoint_dead(monkeypatch):
    """Verify unreachable SAM31_ENDPOINT_URL on a preset scene falls back to sim-depth-seg, not opencv-hsv."""
    monkeypatch.setenv("SAM31_ENDPOINT_URL", "https://127.0.0.1:1/unreachable")
    monkeypatch.delenv("META_API_KEY", raising=False)
    monkeypatch.delenv("SAM_API_KEY", raising=False)
    monkeypatch.delenv("SAM_API_URL", raising=False)
    monkeypatch.delenv("BASETEN_API_KEY", raising=False)

    result = run_worldforge_pipeline(
        scene_id="scene3_articulated_drawer",
        inject_fault=False,
        provider="auto",
        quick_ppo=True,
    )
    assert result["sam_provider_used"] == "sim-depth-seg (offline)"
    assert result["render_diff"]["passed"] is True
    assert result["render_diff"]["mean_iou"] >= 0.75
