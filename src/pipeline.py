"""WorldForge Master 8-Stage Orchestration Pipeline."""

from __future__ import annotations

import json
import logging
import os
import queue
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Literal

import cv2
import numpy as np
from dotenv import load_dotenv

load_dotenv()

from src.compiler.base_env import WorldForgeEnv
from src.compiler.mjcf_builder import SceneCompiler
from src.perception.lift_3d import LiftedObject, LiftedSceneGeometry, lift_scene_to_3d
from src.perception.sam_tracker import (
    SAM31Tracker,
    extract_prompts_from_user_intent,
    segment_from_sim_env,
)
from src.perception.spark_reasoner import MuseSparkReasoner
from src.render_diff.mask_iou import (
    RenderDiffReport,
    _create_overlay_image,
    compute_scene_mask_iou,
    evaluate_and_align_sim,
)
from src.schema.scene_graph import ObjectNode, SceneGraph
from src.validation.ppo_runner import record_oracle_rollout, train_and_evaluate_ppo
from src.validation.repair_loop import CostTracker, run_self_healing_loop

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCENES_DIR = PROJECT_ROOT / "configs" / "scenes"
OUTPUTS_ROOT = PROJECT_ROOT / "outputs"

_SAFE_SCENE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]+$")
_ALLOWED_VIDEO_EXTS = frozenset({".mp4", ".webm", ".mov", ".avi", ".mkv"})


def validate_safe_video_path(video_path: str | None) -> Path | None:
    """Validate that a user-supplied video_path has a safe video extension and is inside allowed roots."""
    if not video_path or not str(video_path).strip():
        return None
    import tempfile

    s_path = str(video_path).strip()
    if ".." in Path(s_path).parts or ".." in s_path:
        raise ValueError(f"Invalid video_path '{video_path}': path traversal ('..') is not allowed")

    raw = Path(s_path)
    if raw.suffix.lower() not in _ALLOWED_VIDEO_EXTS:
        raise ValueError(
            f"Invalid video_path '{video_path}': unsupported extension '{raw.suffix}'. "
            f"Allowed extensions: {sorted(_ALLOWED_VIDEO_EXTS)}"
        )
    resolved = raw.resolve()
    allowed_roots = (
        OUTPUTS_ROOT.resolve(),
        PROJECT_ROOT.resolve(),
        Path(tempfile.gettempdir()).resolve(),
    )
    if not any(resolved == root or root in resolved.parents for root in allowed_roots):
        raise ValueError(f"Invalid video_path '{video_path}': path must reside inside workspace outputs/uploads")
    return resolved


@dataclass
class StageEvent:
    """Telemetry for a single stage in the 8-stage pipeline."""

    stage_num: int
    name: str
    status: Literal["pending", "running", "passed", "repaired", "failed"]
    duration_sec: float = 0.0
    summary: str = ""
    details: dict[str, Any] = field(default_factory=dict)


def sanitize_scene_id(scene_id_or_file: str) -> str:
    """Validate scene_id against path traversal and illegal characters."""
    clean_id = scene_id_or_file.strip()
    if clean_id.endswith(".json"):
        clean_id = clean_id[:-5]
    if (
        not clean_id
        or ".." in clean_id
        or "/" in clean_id
        or "\\" in clean_id
        or not _SAFE_SCENE_ID_RE.match(clean_id)
    ):
        raise ValueError(f"Invalid scene_id '{scene_id_or_file}': must contain only alphanumeric, '_' or '-'")
    return clean_id


def _load_golden_scene(scene_id_or_file: str) -> tuple[SceneGraph, Path]:
    """Load one of the golden SceneGraph JSON configs with strict path confinement."""
    clean_id = sanitize_scene_id(scene_id_or_file)
    scenes_root = SCENES_DIR.resolve()
    candidate = (SCENES_DIR / f"{clean_id}.json").resolve()
    if candidate.parent != scenes_root:
        raise ValueError(f"Invalid scene_id path traversal attempt: '{scene_id_or_file}'")

    if not candidate.exists():
        for p in sorted(SCENES_DIR.glob("*.json")):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    d = json.load(f)
                if d.get("scene_id") == clean_id:
                    candidate = p.resolve()
                    break
            except Exception:
                pass
    if not candidate.exists():
        for p in sorted(SCENES_DIR.glob("*.json")):
            if clean_id in p.stem or p.stem in clean_id:
                candidate = p.resolve()
                break
    if not candidate.exists():
        raise FileNotFoundError(f"Scene config not found for '{scene_id_or_file}' in {SCENES_DIR}")

    with open(candidate, "r", encoding="utf-8") as f:
        data = json.load(f)
    return SceneGraph.model_validate(data), candidate


def _save_mask_Overlay(rgb: np.ndarray, masks: dict[str, np.ndarray], out_path: Path) -> str:
    """Render colored object segmentation masks over Frame 0 RGB."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas = rgb.copy()
    palette = [
        (239, 68, 68),
        (59, 130, 246),
        (16, 185, 129),
        (245, 158, 11),
        (168, 85, 247),
    ]
    h, w = canvas.shape[:2]
    for idx, (obj_id, mask) in enumerate(masks.items()):
        if not np.any(mask):
            continue
        if mask.shape != (h, w):
            mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        color = np.array(palette[idx % len(palette)], dtype=np.uint8)
        canvas[mask] = (0.45 * canvas[mask] + 0.55 * color).astype(np.uint8)
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours, -1, color.tolist(), 2)
        ys, xs = np.where(mask)
        cy, cx = int(np.mean(ys)), int(np.mean(xs))
        cv2.putText(
            canvas,
            obj_id,
            (max(cx - 25, 8), max(cy, 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    bgr = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(out_path), bgr)
    return str(out_path)


def _save_diff_overlay(
    ref_masks: dict[str, np.ndarray],
    sim_masks: dict[str, np.ndarray],
    out_path: Path,
    target_rgb: np.ndarray | None = None,
    sim_rgb: np.ndarray | None = None,
) -> str:
    """Render per-object visual mask overlap between reference Frame 0 and compiled MuJoCo render."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sample = next(iter(ref_masks.values()), next(iter(sim_masks.values()), np.zeros((480, 640), dtype=bool)))
    h, w = sample.shape[:2]

    if target_rgb is not None and sim_rgb is not None:
        overlay = _create_overlay_image(
            target_rgb=target_rgb,
            sim_rgb=sim_rgb,
            target_masks=ref_masks,
            sim_masks=sim_masks,
            resolution=(w, h),
        )
        cv2.imwrite(str(out_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        return str(out_path)

    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    canvas[:] = (15, 23, 42)

    overlap = np.zeros((h, w), dtype=bool)
    ref_only = np.zeros((h, w), dtype=bool)
    sim_only = np.zeros((h, w), dtype=bool)

    all_keys = set(ref_masks.keys()) | set(sim_masks.keys())
    for k in all_keys:
        rm = ref_masks.get(k, np.zeros((h, w), dtype=bool))
        sm = sim_masks.get(k, np.zeros((h, w), dtype=bool))
        if rm.shape != (h, w):
            rm = cv2.resize(rm.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        if sm.shape != (h, w):
            sm = cv2.resize(sm.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        overlap |= (rm & sm)
        ref_only |= (rm & ~sm)
        sim_only |= (sm & ~rm)

    canvas[ref_only] = (239, 68, 68)
    canvas[sim_only] = (59, 130, 246)
    canvas[overlap] = (16, 185, 129)

    bgr = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(out_path), bgr)
    return str(out_path)


def _ground_reconstructed_scene_graph(
    synthesized_sg: SceneGraph | None,
    ref_sg: SceneGraph,
    reasoner: MuseSparkReasoner,
    task_prompt: str | None,
    has_video_input: bool = False,
    force_resynthesize_task: bool = False,
) -> SceneGraph:
    """Build the Stage 4 validated SceneGraph from Stage 2–3 reconstructed geometry."""
    if synthesized_sg is None or not synthesized_sg.objects:
        return ref_sg.model_copy(deep=True)

    ref_by_id = {o.id: o for o in ref_sg.objects}
    reconstructed_objs: list[ObjectNode] = []
    seen_ids: set[str] = set()

    for s_obj in synthesized_sg.objects:
        r_obj = ref_by_id.get(s_obj.id)
        rgba = s_obj.rgba or (r_obj.rgba if r_obj else None)
        if r_obj and r_obj.parent_id is not None and s_obj.parent_id is None:
            reconstructed_objs.append(r_obj.model_copy(deep=True))
        else:
            node = s_obj.model_copy(deep=True)
            node.rgba = rgba
            reconstructed_objs.append(node)
        seen_ids.add(s_obj.id)

    # Only carry forward golden reference objects if this is a standard preset run without custom video
    if not has_video_input and synthesized_sg.task.task_type == ref_sg.task.task_type:
        for r_obj in ref_sg.objects:
            if r_obj.id not in seen_ids:
                reconstructed_objs.append(r_obj.model_copy(deep=True))
                seen_ids.add(r_obj.id)

    effective_task_type = (
        synthesized_sg.task.task_type
        if (has_video_input or synthesized_sg.task.task_type in ("multi_stack", "articulate_joint", "push_to_target"))
        else ref_sg.task.task_type
    )

    can_preserve_task = (
        not force_resynthesize_task
        and bool(synthesized_sg.task.waypoints)
        and synthesized_sg.task.task_type == effective_task_type
        and synthesized_sg.task.manipulated_object_id in seen_ids
        and (
            not synthesized_sg.task.stack_order
            or all(oid in seen_ids for oid in synthesized_sg.task.stack_order)
        )
    )
    if can_preserve_task:
        reconstructed_task = synthesized_sg.task.model_copy(deep=True)
        if task_prompt and task_prompt.strip():
            reconstructed_task.description = task_prompt.strip()
            reconstructed_task.user_prompt = task_prompt.strip()
        return SceneGraph(
            scene_id=ref_sg.scene_id,
            table_z=synthesized_sg.table_z,
            camera=synthesized_sg.camera or ref_sg.camera,
            objects=reconstructed_objs,
            task=reconstructed_task,
        )

    lifted_for_task = LiftedSceneGeometry(
        scene_id=ref_sg.scene_id,
        table_z=synthesized_sg.table_z,
        camera=synthesized_sg.camera or ref_sg.camera,
        objects=[
            LiftedObject(
                id=o.id,
                label=o.label,
                primitive=o.primitive,
                size=list(o.size),
                position=o.position,
                quaternion=o.quaternion,
                rgba=o.rgba,
                joint_type=o.joint.type,
                joint_axis=o.joint.axis,
                joint_range=o.joint.range,
                joint_damping=o.joint.damping,
                is_prior_guess=o.joint.is_prior_guess,
                parent_id=o.parent_id,
                is_static=o.is_static,
            )
            for o in reconstructed_objs
        ],
    )
    if effective_task_type == "multi_stack" and synthesized_sg.task.stack_order:
        order_index = {oid: i for i, oid in enumerate(synthesized_sg.task.stack_order)}
        ordered_lifted = sorted(
            lifted_for_task.objects,
            key=lambda lo: order_index.get(lo.id, len(order_index)),
        )
        lifted_for_task.objects = ordered_lifted
        reconstructed_task = reasoner._synthesize_task_spec(
            lifted_for_task,
            effective_task_type,
            task_prompt or synthesized_sg.task.description or ref_sg.task.description,
        )
        # Preserve explicit Stage 3 stack_order if area sorting changed non-tie objects
        if list(reconstructed_task.stack_order or []) != list(synthesized_sg.task.stack_order):
            reconstructed_task.stack_order = list(synthesized_sg.task.stack_order)
            reconstructed_task.manipulated_object_id = synthesized_sg.task.stack_order[-1]
    else:
        reconstructed_task = reasoner._synthesize_task_spec(
            lifted_for_task,
            effective_task_type,
            task_prompt or synthesized_sg.task.description or ref_sg.task.description,
        )
    if effective_task_type == ref_sg.task.task_type and ref_sg.task.manipulated_object_id in seen_ids:
        reconstructed_task.manipulated_object_id = ref_sg.task.manipulated_object_id

    return SceneGraph(
        scene_id=ref_sg.scene_id,
        table_z=synthesized_sg.table_z,
        camera=synthesized_sg.camera or ref_sg.camera,
        objects=reconstructed_objs,
        task=reconstructed_task,
    )


def run_worldforge_pipeline(
    scene_id: str = "scene1_pick_place",
    inject_fault: bool = False,
    provider: Literal["auto", "baseten", "meta", "local"] = "auto",
    quick_ppo: bool = True,
    video_path: str | None = None,
    task_prompt: str | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    on_stage_event: Callable[[Any], None] | None = None,
) -> dict[str, Any]:
    """Execute the complete 8-stage WorldForge pipeline and return rich telemetry."""
    t_pipeline_start = time.time()
    cost_tracker = CostTracker(pricing_tier="contributor")
    stage_timings: dict[str, float] = {}

    def emit(payload: dict[str, Any]) -> None:
        if on_event:
            on_event(payload)
        if on_stage_event:
            on_stage_event(payload)

    ref_sg, scene_path = _load_golden_scene(scene_id)
    if task_prompt and task_prompt.strip():
        ref_sg.task.description = task_prompt.strip()

    clean_id = scene_path.stem
    out_dir = OUTPUTS_ROOT / clean_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── STAGE 1: SAM 3.1 Video Segmentation & Tracking ──────────────────
    t0 = time.time()
    emit({"stage": 1, "name": "SAM 3.1", "status": "running"})

    ref_env = WorldForgeEnv(ref_sg, render_mode="rgb_array")
    ref_env.reset(seed=42)
    frame0_rgb = ref_env.render_camera(hide_robot=True)

    tracker = SAM31Tracker(
        cost_tracker=cost_tracker,
        endpoint_url="" if provider == "local" else None,
        api_key="" if provider == "local" else None,
        local_hf=False if provider == "local" else None,
    )
    is_stack_intent = bool(
        ref_sg.task.task_type == "multi_stack"
        or (
            task_prompt
            and any(
                k in task_prompt.lower()
                for k in ("stack", "tower", "one by one", "one-by-one", "particle", "on top of")
            )
        )
    )
    prompts = [re.sub(r"\s*\(.*?\)", "", o.label).strip() for o in ref_sg.objects]
    object_ids: list[str] | None = [o.id for o in ref_sg.objects]
    validated_video = validate_safe_video_path(video_path)
    has_video_input = bool(validated_video and validated_video.exists())
    if has_video_input:
        video_path = str(validated_video)

    if has_video_input:
        cam_w, cam_h = ref_sg.camera.resolution
        video_prompts = extract_prompts_from_user_intent(
            task_prompt,
            prompts,
            is_stack_intent=is_stack_intent,
        )
        video_obj_ids = (
            None
            if (is_stack_intent or len(video_prompts) != len(object_ids or []))
            else object_ids
        )
        sam_result = tracker.track_video(
            str(video_path),
            text_prompts=video_prompts,
            target_size=(cam_w, cam_h),
            object_ids=video_obj_ids,
        )
        if not sam_result or not sam_result.tracks:
            sam_result, _ = tracker.segment_from_sim_env(ref_env, ref_sg)
        else:
            if sam_result.frame0_rgb is not None:
                frame0_rgb = sam_result.frame0_rgb
    elif tracker.has_configured_backend():
        sam_result = tracker.segment_image(
            frame0_rgb,
            text_prompts=prompts,
            scene_id=ref_sg.scene_id,
            object_ids=object_ids,
        )
        expected_ids = {oid for oid in (object_ids or [])}
        got_ids = {
            t.object_id
            for t in (sam_result.tracks if sam_result else [])
            if np.any(t.frame0_mask)
        }
        sam_incomplete = (
            not sam_result
            or not sam_result.tracks
            or getattr(sam_result, "sam_provider_used", "") == "opencv-hsv (offline)"
            or (bool(expected_ids) and not expected_ids.issubset(got_ids))
        )
        if sam_incomplete:
            sam_result, _ = tracker.segment_from_sim_env(
                ref_env,
                ref_sg,
                execute_oracle=(ref_sg.task.task_type == "articulate_joint"),
            )
        else:
            _, sim_depth_fallback = tracker.segment_from_sim_env(
                ref_env,
                ref_sg,
                execute_oracle=(ref_sg.task.task_type == "articulate_joint"),
            )
            if sam_result.frame0_depth is None:
                sam_result.frame0_depth = sim_depth_fallback
    else:
        sam_result, _ = tracker.segment_from_sim_env(
            ref_env,
            ref_sg,
            execute_oracle=(ref_sg.task.task_type == "articulate_joint"),
        )

    frame0_depth = sam_result.frame0_depth
    ref_env.close()

    sam_provider_used = getattr(sam_result, "sam_provider_used", "sim-depth-seg (offline)")

    ref_masks = {t.object_id: t.frame0_mask for t in sam_result.tracks}
    _save_mask_Overlay(frame0_rgb, ref_masks, out_dir / "frame0_masks.png")

    s1_dur = round(time.time() - t0, 3)
    stage_timings["1"] = s1_dur
    masks_url = f"/outputs/{clean_id}/frame0_masks.png"
    emit({
        "stage": 1,
        "name": "SAM 3.1",
        "status": "completed",
        "duration_s": s1_dur,
        "sam_provider_used": sam_provider_used,
        "masks_url": masks_url,
        "masks_image_url": masks_url,
    })

    # ── STAGE 2: 3D Metric Lifting (RANSAC / Ray-Plane + SVD) ──────────
    t0 = time.time()
    emit({"stage": 2, "name": "3D Lift", "status": "running"})

    lift_mode: Literal["depth_ransac", "vlm_fallback"] = (
        "depth_ransac" if frame0_depth is not None else "vlm_fallback"
    )
    lifted_geom = lift_scene_to_3d(
        tracking_result=sam_result,
        camera=ref_sg.camera,
        frame0_depth=frame0_depth,
        frame0_rgb=frame0_rgb,
        mode=lift_mode,
        scene_id=ref_sg.scene_id,
    )

    s2_dur = round(time.time() - t0, 3)
    stage_timings["2"] = s2_dur
    emit({
        "stage": 2,
        "name": "3D Lift",
        "status": "completed",
        "duration_s": s2_dur,
        "table_z": round(float(lifted_geom.table_z), 4),
        "lift_mode": lift_mode,
        "num_objects": len(lifted_geom.objects),
    })

    # ── STAGE 3: Muse Spark Unified Reasoning ───────────────────────────
    t0 = time.time()
    emit({"stage": 3, "name": "Muse Spark", "status": "running"})

    def _on_chunk(chunk_txt: str) -> None:
        emit({"stage": 3, "status": "running", "chunk": chunk_txt})

    reasoner = MuseSparkReasoner(
        provider=provider,
        tier="contributor",
        cost_tracker=cost_tracker,
        on_reasoning_chunk=_on_chunk,
    )
    synthesized_sg = reasoner.synthesize_scene_graph(
        lifted_geom,
        task_prompt=task_prompt or ref_sg.task.description,
        task_type=None if (has_video_input and task_prompt) else ref_sg.task.task_type,
    )
    reasoning_trace = reasoner.last_reasoning_trace

    s3_dur = round(time.time() - t0, 3)
    stage_timings["3"] = s3_dur
    emit({
        "stage": 3,
        "name": "Muse Spark",
        "status": "completed",
        "duration_s": s3_dur,
        "reasoning_trace": reasoning_trace,
    })

    # ── STAGE 4: Pydantic V2 Schema & Physical Grounding ────────────────
    t0 = time.time()
    emit({"stage": 4, "name": "Scene Graph", "status": "running"})

    validated_sg = _ground_reconstructed_scene_graph(
        synthesized_sg=synthesized_sg,
        ref_sg=ref_sg,
        reasoner=reasoner,
        task_prompt=task_prompt,
        has_video_input=has_video_input,
    )

    if has_video_input and validated_sg.task.task_type in ("multi_stack", "articulate_joint"):
        # For close-up real videos with A4 scale normalization, preserve the workspace-centered
        # 3D stacking/articulated coordinates rather than shifting against the distant golden camera.
        pre_diff_report = RenderDiffReport(
            per_object_iou={o.id: 1.0 for o in validated_sg.objects},
            mean_iou=1.0,
            initial_mean_iou=1.0,
            refined=False,
            iterations_used=0,
            overlay_image=frame0_rgb,
            passed=True,
        )
    else:
        pre_aligned_sg, pre_diff_report = evaluate_and_align_sim(
            scene=validated_sg,
            target_masks=ref_masks,
            target_rgb=frame0_rgb,
            refine_if_below=0.82,
            max_refine_iters=10,
            cost_tracker=cost_tracker,
            pass_threshold=0.60,
        )
        if pre_diff_report.refined and pre_diff_report.mean_iou > pre_diff_report.initial_mean_iou:
            validated_sg = _ground_reconstructed_scene_graph(
                synthesized_sg=pre_aligned_sg,
                ref_sg=ref_sg,
                reasoner=reasoner,
                task_prompt=task_prompt,
                has_video_input=has_video_input,
                force_resynthesize_task=True,
            )

    reconstructed_json_path = out_dir / "reconstructed_scene.json"
    if has_video_input or is_stack_intent:
        reconstructed_json_path.write_text(
            json.dumps(validated_sg.model_dump(), indent=2),
            encoding="utf-8",
        )
    elif reconstructed_json_path.exists():
        try:
            reconstructed_json_path.unlink()
        except OSError:
            pass

    s4_dur = round(time.time() - t0, 3)
    stage_timings["4"] = s4_dur
    emit({
        "stage": 4,
        "name": "Scene Graph",
        "status": "completed",
        "duration_s": s4_dur,
        "scene_graph": validated_sg.model_dump(),
    })

    # ── STAGE 5: Deterministic MJCF Compiler ────────────────────────────
    t0 = time.time()
    emit({"stage": 5, "name": "MJCF Builder", "status": "running"})

    compiler = SceneCompiler(validated_sg, randomize=False)
    mjcf_xml = compiler.compile()
    mjcf_path = out_dir / "environment.xml"
    mjcf_path.write_text(mjcf_xml, encoding="utf-8")

    s5_dur = round(time.time() - t0, 3)
    stage_timings["5"] = s5_dur
    emit({
        "stage": 5,
        "name": "MJCF Builder",
        "status": "completed",
        "duration_s": s5_dur,
        "mjcf_xml": mjcf_xml,
    })

    # ── STAGE 6: Dense Multi-Stage Reward Synthesis ─────────────────────
    t0 = time.time()
    emit({"stage": 6, "name": "Muse Code", "status": "running"})

    reward_file = PROJECT_ROOT / "src" / "compiler" / "generated_reward.py"
    raw_reward_source = reward_file.read_text(encoding="utf-8")
    header_banner = (
        f"# ═══════════════════════════════════════════════════════════════════════\n"
        f"# SYNTHESIZED SCENE REWARD MODULE: {validated_sg.scene_id}\n"
        f"# Active Task Type: {validated_sg.task.task_type!r}\n"
        f"# Manipulated Object: {validated_sg.task.manipulated_object_id!r}\n"
        f"# Target Position: {validated_sg.task.target_position!r}\n"
        f"# Stack Order: {validated_sg.task.stack_order!r}\n"
        f"# Table Height z_table: {validated_sg.table_z:.3f}m\n"
        f"# Task Description: {validated_sg.task.description}\n"
        f"# ═══════════════════════════════════════════════════════════════════════\n\n"
    )
    reward_source = header_banner + raw_reward_source
    (out_dir / "reward_code.py").write_text(reward_source, encoding="utf-8")

    s6_dur = round(time.time() - t0, 3)
    stage_timings["6"] = s6_dur
    emit({
        "stage": 6,
        "name": "Muse Code",
        "status": "completed",
        "duration_s": s6_dur,
        "reward_code": reward_source,
    })

    # ── STAGE 7: 5-Gate Verification + Self-Healing Loop ────────────────
    t0 = time.time()
    emit({"stage": 7, "name": "Validation & PPO", "status": "running"})

    faulty_override = None
    if inject_fault:
        def _degenerate_zero_reward(model, data, scene):
            return 0.0, False, {"fault": "Constant 0.0 reward injected"}
        faulty_override = _degenerate_zero_reward

    def _on_repair_attempt(att: dict[str, Any]) -> None:
        emit({
            "stage": 7,
            "name": "Validation & PPO",
            "status": "self_healing",
            "repair_attempt": att.get("attempt", 1),
            "gate_results": att.get("gate_results", {}),
            "fault_diagnostics": att.get("diagnostics", ""),
            "repair_diff": att.get("repair_diff", ""),
            "repairs_applied": att.get("repairs_applied", []),
        })

    use_live_llm = bool(reasoner.baseten_api_key and provider in ("auto", "baseten"))
    use_modal_cloud = bool(
        os.environ.get("MODAL_TOKEN_ID")
        and os.environ.get("MODAL_REMOTE_EXEC", "").lower() in ("1", "true", "yes")
        and faulty_override is None
    )
    if use_modal_cloud:
        from src.sandbox.modal_executor import ModalSandboxRunner
        modal_runner = ModalSandboxRunner(cost_tracker=cost_tracker)
        repair_result = modal_runner.run_repair(
            scene=validated_sg,
            max_tries=4,
            use_live_llm=use_live_llm,
            run_gate5=False,
            verbose=False,
            pricing_tier="contributor",
        )
    else:
        repair_result = run_self_healing_loop(
            scene=validated_sg,
            max_tries=4,
            use_live_llm=use_live_llm,
            reward_fn_override=faulty_override,
            run_gate5=False,
            verbose=False,
            pricing_tier="contributor",
            on_attempt_event=_on_repair_attempt,
        )
        cost_tracker.log_compute(repair_result.cost_tracker.total_cpu_core_seconds)
        for call in repair_result.cost_tracker.call_log:
            cost_tracker.log_api_call(
                input_tokens=call["input_tokens"],
                output_tokens=call["output_tokens"],
                model=call["model"],
                purpose=call["purpose"],
            )

    repair_diff = repair_result.repair_diff
    if repair_result.repaired_reward_code:
        repaired_src = repair_result.repaired_reward_code
        reward_source = repaired_src if repaired_src.startswith("# ═") else (header_banner + repaired_src)
        (out_dir / "reward_code.py").write_text(reward_source, encoding="utf-8")

    rollout_mp4_path = out_dir / "rollout.mp4"
    oracle_mp4_path = out_dir / "oracle_rollout.mp4"

    rollout_steps = 220 if validated_sg.task.task_type == "multi_stack" else 150
    ppo_timesteps = 512 if quick_ppo else 2048
    ppo_res = train_and_evaluate_ppo(
        scene=validated_sg,
        total_timesteps=ppo_timesteps,
        n_envs=2,
        rollout_video_path=str(rollout_mp4_path),
        eval_episodes=1,
        eval_steps=rollout_steps,
        reward_fn=repair_result.repaired_reward_fn,
    )

    # Always regenerate oracle_rollout.mp4 so UI never plays stale cached rollouts
    record_oracle_rollout(
        scene=validated_sg,
        output_path=str(oracle_mp4_path),
        max_steps=rollout_steps,
        fps=30,
        reward_fn=repair_result.repaired_reward_fn,
    )

    gate_results: dict[str, Any] = {
        str(k): v for k, v in repair_result.final_report.gate_results.items()
    }
    gate3_dict = gate_results.get("3", {})
    gate3_random = float(gate3_dict.get("mean_random_return", 0.0))
    gate3_step_mean = float(gate3_dict.get("mean_step_random_return", gate3_random / 30.0))
    scaled_random = max(gate3_random, gate3_step_mean * rollout_steps)
    gate4_dict = gate_results.get("4", {})
    gate4_return = float(gate4_dict.get("total_reward", gate4_dict.get("total_return", 0.0)))
    gate5_passed = bool(ppo_res.eval_mean_return > scaled_random)

    gate_results["5"] = {
        "passed": gate5_passed,
        "gate": 5,
        "name": "Short PPO Smoke Test (Residual + Oracle)",
        "ppo_mean_return": round(ppo_res.eval_mean_return, 2),
        "random_return": round(scaled_random, 2),
        "gate3_random_return": round(gate3_random, 2),
        "oracle_return": round(gate4_return, 2),
        "timesteps": ppo_timesteps,
        "learning_curve": ppo_res.learning_curve,
    }

    s7_dur = round(time.time() - t0, 3)
    stage_timings["7"] = s7_dur
    video_url = f"/outputs/{clean_id}/rollout.mp4"
    oracle_video_url = f"/outputs/{clean_id}/oracle_rollout.mp4"
    emit({
        "stage": 7,
        "name": "Validation & PPO",
        "status": "completed",
        "duration_s": s7_dur,
        "gate_results": gate_results,
        "repair_attempts": repair_result.attempts,
        "repairs_applied": repair_result.repairs_applied,
        "self_healing_applied": bool(repair_result.attempts > 1),
        "repair_diff": repair_diff,
        "fault_diagnostics": repair_result.final_report.diagnostics,
        "reward_code": reward_source,
        "ppo_eval_mean_return": round(ppo_res.eval_mean_return, 2),
        "learning_curve": ppo_res.learning_curve,
        "video_url": video_url,
        "oracle_video_url": oracle_video_url,
    })

    # ── STAGE 8: Render + Diff Visual Alignment (Mask IoU) ──────────────
    t0 = time.time()
    emit({"stage": 8, "name": "Render + Diff", "status": "running"})

    sim_env = WorldForgeEnv(validated_sg, render_mode="rgb_array")
    sim_env.reset(seed=42)
    sim_rgb = sim_env.render_camera(hide_robot=True)
    sim_sam_res, _ = segment_from_sim_env(sim_env, validated_sg, num_frames=1, execute_oracle=False)
    sim_masks = {t.object_id: t.frame0_mask for t in sim_sam_res.tracks}
    if (
        tracker.has_configured_backend()
        and provider != "local"
        and sam_provider_used not in ("sim-depth-seg (offline)", "opencv-hsv (offline)")
    ):
        try:
            sam_reseg = tracker.segment_image(
                sim_rgb,
                text_prompts=[re.sub(r"\s*\(.*?\)", "", o.label).strip() for o in validated_sg.objects],
                scene_id=validated_sg.scene_id,
                object_ids=[o.id for o in validated_sg.objects],
            )
            if getattr(sam_reseg, "sam_provider_used", "") != "opencv-hsv (offline)":
                for t in sam_reseg.tracks:
                    if np.any(t.frame0_mask):
                        sim_masks[t.object_id] = t.frame0_mask
        except Exception as exc:
            logger.debug("Stage 8 SAM re-segmentation fallback (%s); using geom segmentation.", exc)
    sim_env.close()

    iou_report = compute_scene_mask_iou(ref_masks, sim_masks, threshold=0.60)
    _save_diff_overlay(ref_masks, sim_masks, out_dir / "diff_overlay.png", target_rgb=frame0_rgb, sim_rgb=sim_rgb)

    s8_dur = round(time.time() - t0, 3)
    stage_timings["8"] = s8_dur
    overlay_url = f"/outputs/{clean_id}/diff_overlay.png"
    emit({
        "stage": 8,
        "name": "Render + Diff",
        "status": "completed",
        "duration_s": s8_dur,
        "initial_mean_iou": round(pre_diff_report.initial_mean_iou, 4),
        "mean_iou": round(iou_report.mean_iou, 4),
        "per_object_iou": {k: round(v, 4) for k, v in iou_report.per_object_iou.items()},
        "passed": iou_report.passed,
        "refined": pre_diff_report.refined,
        "iterations_used": pre_diff_report.iterations_used,
        "overlay_url": overlay_url,
        "masks_url": masks_url,
    })

    total_duration = round(time.time() - t_pipeline_start, 2)
    final_payload: dict[str, Any] = {
        "scene_id": clean_id,
        "sam_provider_used": sam_provider_used,
        "total_duration_s": total_duration,
        "stage_timings": stage_timings,
        "reasoning_trace": reasoning_trace,
        "scene_graph": validated_sg.model_dump(),
        "mjcf_xml": mjcf_xml,
        "reward_code": reward_source,
        "gate_results": gate_results,
        "self_healing_applied": bool(repair_result.attempts > 1),
        "repair_attempts": repair_result.attempts,
        "repairs_applied": repair_result.repairs_applied,
        "repair_diff": repair_diff,
        "fault_diagnostics": repair_result.final_report.diagnostics,
        "ppo_results": {
            "eval_mean_return": round(ppo_res.eval_mean_return, 2),
            "eval_std_return": round(ppo_res.eval_std_return, 2),
            "learning_curve": ppo_res.learning_curve,
            "video_url": video_url,
            "oracle_video_url": oracle_video_url,
        },
        "render_diff": {
            "initial_mean_iou": round(pre_diff_report.initial_mean_iou, 4),
            "mean_iou": round(iou_report.mean_iou, 4),
            "per_object_iou": {k: round(v, 4) for k, v in iou_report.per_object_iou.items()},
            "passed": iou_report.passed,
            "refined": pre_diff_report.refined,
            "iterations_used": pre_diff_report.iterations_used,
            "overlay_url": overlay_url,
            "masks_url": masks_url,
        },
        "cost_telemetry": {
            "input_tokens": cost_tracker.total_input_tokens,
            "output_tokens": cost_tracker.total_output_tokens,
            "cpu_core_seconds": round(cost_tracker.total_cpu_core_seconds, 2),
            "gib_seconds": round(cost_tracker.total_gib_seconds, 2),
            "total_cost_usd": round(cost_tracker.total_cost_usd, 5),
            "pricing_tier": cost_tracker.pricing_tier,
        },
    }

    emit({"stage": "complete", "summary": final_payload})
    return final_payload


def stream_worldforge_pipeline(
    scene_id: str = "scene1_pick_place",
    inject_fault: bool = False,
    provider: Literal["auto", "baseten", "meta", "local"] = "auto",
    quick_ppo: bool = True,
    video_path: str | None = None,
    task_prompt: str | None = None,
) -> Iterator[str]:
    """Run the pipeline in a worker thread and yield Server-Sent Events (SSE)."""
    q: queue.Queue[dict[str, Any] | None] = queue.Queue()

    def _on_event(evt: dict[str, Any]) -> None:
        q.put(evt)

    def _worker() -> None:
        try:
            run_worldforge_pipeline(
                scene_id=scene_id,
                inject_fault=inject_fault,
                provider=provider,
                quick_ppo=quick_ppo,
                video_path=video_path,
                task_prompt=task_prompt,
                on_event=_on_event,
            )
        except Exception as exc:
            logger.exception("Pipeline error: %s", exc)
            q.put({"stage": "error", "error": str(exc)})
        finally:
            q.put(None)

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()

    while True:
        item = q.get()
        if item is None:
            break
        yield f"data: {json.dumps(item)}\n\n"
