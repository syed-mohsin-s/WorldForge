"""WorldForge Base Gymnasium Environment.

Wraps a compiled MuJoCo 3.17 scene featuring the 7-DoF Franka Emika Panda arm
and 2-finger Franka Hand with 4-DoF Cartesian delta control via real-time
Jacobian Damped Least Squares (DLS) IK.

Action space
    ``Box([-1,-1,-1,-1], [1,1,1,1], float32)``
    Dimensions: ``[dx, dy, dz, gripper_cmd]``
    * xyz deltas are scaled to a maximum of 2 cm per ``step()`` call.
    * ``gripper_cmd``: -1 -> fully closed (0.0 cm), +1 -> fully open (8.0 cm span).

Observation space (flat float32 vector)
    [ee_pos(3), finger_state(2), obj_pos(3*N), obj_vel(6*N), target(3)]

Reward
    Pluggable via ``reward_fn(model, data, scene) -> (reward, terminated, info)``.
    Default uses ``generated_reward.compute_reward`` if available, else
    negative Euclidean distance from manipulated object to target.
"""

from __future__ import annotations

import os
import sys
from typing import Any, Callable

import gymnasium as gym
import mujoco
import numpy as np

from src.compiler.mjcf_builder import (
    PANDA_BODY_NAMES,
    compile_scene_to_mjcf,
)
from src.schema.scene_graph import SceneGraph

# Type alias for the pluggable reward function
RewardFn = Callable[[mujoco.MjModel, mujoco.MjData, SceneGraph], tuple[float, bool, dict]]

PANDA_Q_HOME = np.array([0.0, -0.35, 0.0, -2.05, 0.0, 1.70, -0.7853], dtype=np.float64)
PANDA_EE_R_GOAL = np.array(
    [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]],
    dtype=np.float64,
)


def _get_default_reward() -> RewardFn:
    """Return the best available default reward function."""
    try:
        from src.compiler.generated_reward import compute_reward
        return compute_reward
    except ImportError:
        return _fallback_reward


def _fallback_reward(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    scene: SceneGraph,
) -> tuple[float, bool, dict]:
    """Negative L2 distance from manipulated object to target (fallback)."""
    obj_id = scene.task.manipulated_object_id
    target = scene.task.target_position

    try:
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, obj_id)
        obj_pos = data.xpos[body_id].copy()
    except Exception:
        obj_pos = np.zeros(3)

    if target is not None:
        dist = float(np.linalg.norm(obj_pos - np.array(target)))
        reward = -dist
        terminated = dist < 0.02
    else:
        reward = 0.0
        terminated = False

    return reward, terminated, {"obj_pos": obj_pos.tolist()}


class WorldForgeEnv(gym.Env):
    """Gymnasium environment backed by a WorldForge SceneGraph and Franka Panda arm."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 25}

    def __init__(
        self,
        scene: SceneGraph,
        reward_fn: RewardFn | None = None,
        randomize: bool = False,
        render_mode: str | None = "rgb_array",
        n_substeps: int = 10,
        max_delta_m: float = 0.02,
        max_episode_steps: int = 400,
        settle_steps_required: int = 1,
        randomize_reset: bool = False,
    ) -> None:
        super().__init__()

        self.scene = scene
        self.reward_fn = reward_fn if reward_fn is not None else _get_default_reward()
        self.randomize = randomize
        self.render_mode = render_mode
        self.n_substeps = n_substeps
        self.max_delta = max_delta_m
        self.max_episode_steps = max_episode_steps
        self.settle_steps_required = max(1, int(settle_steps_required))
        self.randomize_reset = randomize_reset
        self._elapsed_steps = 0
        self._settle_steps = 0

        xml = compile_scene_to_mjcf(scene, randomize=randomize)
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self._ik_data = mujoco.MjData(self.model)

        # Cache object body ids and freejoint addresses
        self._obj_body_ids: list[int] = []
        self._free_qpos_addrs: list[int] = []
        for obj in scene.objects:
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, obj.id)
            if bid >= 0:
                self._obj_body_ids.append(bid)
            fj_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{obj.id}_free")
            if fj_id >= 0:
                self._free_qpos_addrs.append(int(self.model.jnt_qposadr[fj_id]))

        n_objs = len(self._obj_body_ids)
        obs_dim = 3 + 2 + 3 * n_objs + 6 * n_objs + 3
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(4,), dtype=np.float32
        )

        self._renderer: mujoco.Renderer | None = None
        self._cam_id: int = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_CAMERA, "render_cam"
        )

        # Franka Panda kinematics, actuators, and Jacobian buffers
        self._ee_site_id: int = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_site"
        )
        arm_jids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"joint{i}")
            for i in range(1, 8)
        ]
        self._arm_qpos_adr = np.array([self.model.jnt_qposadr[j] for j in arm_jids], dtype=int)
        self._arm_dof_adr = np.array([self.model.jnt_dofadr[j] for j in arm_jids], dtype=int)
        self._arm_q_low = np.array([self.model.jnt_range[j, 0] for j in arm_jids], dtype=np.float64)
        self._arm_q_high = np.array([self.model.jnt_range[j, 1] for j in arm_jids], dtype=np.float64)
        self._arm_act_ids = np.array(
            [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"actuator{i}") for i in range(1, 8)],
            dtype=int,
        )

        self._finger_jnt_L = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, "finger_joint1"
        )
        self._finger_jnt_R = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, "finger_joint2"
        )
        self._finger_q_L = int(self.model.jnt_qposadr[self._finger_jnt_L])
        self._finger_q_R = int(self.model.jnt_qposadr[self._finger_jnt_R])

        self._finger_act_L = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "finger_actuator_1"
        )
        self._finger_act_R = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "finger_actuator_2"
        )

        self._arm_body_ids: dict[str, int] = {
            name: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            for name in PANDA_BODY_NAMES
        }

        self._jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        self._jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        self._ee_target = np.array([0.0, 0.0, self.scene.table_z + 0.25], dtype=np.float64)

    # ------------------------------------------------------------------
    # Inverse Kinematics & Arm State Helpers
    # ------------------------------------------------------------------

    def _solve_ik(
        self,
        target_pos: np.ndarray,
        q_seed: np.ndarray,
        n_iters: int = 6,
        lam: float = 0.025,
        rot_weight: float = 0.7,
        nullspace_gain: float = 0.08,
        step_limit: float = 0.15,
    ) -> np.ndarray:
        """Solve 6-DoF Jacobian DLS IK toward ``target_pos`` with downward hand orientation."""
        self._ik_data.qpos[self._arm_qpos_adr] = q_seed
        for _ in range(n_iters):
            mujoco.mj_fwdPosition(self.model, self._ik_data)
            pos_err = target_pos - self._ik_data.site_xpos[self._ee_site_id]
            r_cur = self._ik_data.site_xmat[self._ee_site_id].reshape(3, 3)
            rot_err = 0.5 * (
                np.cross(r_cur[:, 0], PANDA_EE_R_GOAL[:, 0])
                + np.cross(r_cur[:, 1], PANDA_EE_R_GOAL[:, 1])
                + np.cross(r_cur[:, 2], PANDA_EE_R_GOAL[:, 2])
            )
            if np.linalg.norm(pos_err) < 2e-4 and np.linalg.norm(rot_err) < 1e-3:
                break

            err = np.concatenate([pos_err, rot_weight * rot_err])
            mujoco.mj_jacSite(self.model, self._ik_data, self._jacp, self._jacr, self._ee_site_id)
            jac = np.vstack([self._jacp[:, self._arm_dof_adr], self._jacr[:, self._arm_dof_adr]])
            jjt = jac @ jac.T + (lam * lam) * np.eye(6)
            j_pinv = jac.T @ np.linalg.inv(jjt)
            null_proj = np.eye(7) - j_pinv @ jac
            q_cur = self._ik_data.qpos[self._arm_qpos_adr]
            dq = j_pinv @ err + null_proj @ (nullspace_gain * (PANDA_Q_HOME - q_cur))
            dq = np.clip(dq, -step_limit, step_limit)
            self._ik_data.qpos[self._arm_qpos_adr] = np.clip(
                q_cur + dq, self._arm_q_low, self._arm_q_high
            )
        return self._ik_data.qpos[self._arm_qpos_adr].copy()

    def get_ee_pos(self) -> np.ndarray:
        """Return live world-space [x, y, z] position of the Panda TCP ``ee_site``."""
        return self.data.site_xpos[self._ee_site_id].copy()

    def get_arm_joint_angles(self) -> list[float]:
        """Return 9 joint coordinates: [joint1..joint7 (rad), finger_joint1, finger_joint2 (m)]."""
        arm_q = [float(self.data.qpos[adr]) for adr in self._arm_qpos_adr]
        arm_q.append(float(self.data.qpos[self._finger_q_L]))
        arm_q.append(float(self.data.qpos[self._finger_q_R]))
        return arm_q

    def get_arm_transforms(self) -> dict[str, dict[str, list[float]]]:
        """Return MuJoCo world ``xpos`` and ``xquat`` ([w,x,y,z]) for each Panda link."""
        transforms: dict[str, dict[str, list[float]]] = {}
        for name, bid in self._arm_body_ids.items():
            if bid >= 0:
                transforms[name] = {
                    "pos": [float(v) for v in self.data.xpos[bid]],
                    "quat": [float(v) for v in self.data.xquat[bid]],
                }
        return transforms

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        self._elapsed_steps = 0
        self._settle_steps = 0

        mujoco.mj_resetData(self.model, self.data)
        deterministic = bool(options and options.get("deterministic", False))
        if self.randomize_reset and not deterministic:
            for qadr in self._free_qpos_addrs:
                jitter_xy = self.np_random.uniform(-0.01, 0.01, size=2)
                self.data.qpos[qadr : qadr + 2] += jitter_xy

        self._ee_target = np.array([0.0, 0.0, self.scene.table_z + 0.25], dtype=np.float64)
        q_init = self._solve_ik(self._ee_target, PANDA_Q_HOME, n_iters=80)
        self.data.qpos[self._arm_qpos_adr] = q_init
        self.data.qpos[self._finger_q_L] = 0.04
        self.data.qpos[self._finger_q_R] = 0.04
        self.data.qvel[:] = 0.0
        self.data.ctrl[self._arm_act_ids] = q_init
        self.data.ctrl[self._finger_act_L] = 0.04
        self.data.ctrl[self._finger_act_R] = 0.04
        mujoco.mj_forward(self.model, self.data)
        return self._obs(), {"success": False, "is_success": False}

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        self._elapsed_steps += 1
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)

        # Update Cartesian target with 3 cm anti-windup tether to live TCP pose
        cur_ee = self.get_ee_pos()
        self._ee_target = self._ee_target + action[:3].astype(np.float64) * self.max_delta
        diff = self._ee_target - cur_ee
        dnorm = float(np.linalg.norm(diff))
        if dnorm > 0.03:
            self._ee_target = cur_ee + diff * (0.03 / dnorm)

        tz = float(self.scene.table_z)
        self._ee_target[0] = float(np.clip(self._ee_target[0], -0.30, 0.30))
        self._ee_target[1] = float(np.clip(self._ee_target[1], -0.30, 0.30))
        self._ee_target[2] = float(np.clip(self._ee_target[2], tz + 0.02, tz + 0.50))

        # Gripper command: map [-1, 1] -> [0, 0.04] per finger
        grip_target = float((action[3] + 1.0) / 2.0 * 0.04)
        self.data.ctrl[self._finger_act_L] = grip_target
        self.data.ctrl[self._finger_act_R] = grip_target

        # Real-time 6D Jacobian DLS IK driving 7 arm position actuators
        q_des = self._solve_ik(self._ee_target, self.data.qpos[self._arm_qpos_adr], n_iters=6)
        self.data.ctrl[self._arm_act_ids] = q_des

        for _ in range(self.n_substeps):
            mujoco.mj_step(self.model, self.data)

        obs = self._obs()
        reward, raw_terminated, info = self.reward_fn(self.model, self.data, self.scene)
        info = dict(info)

        if self.settle_steps_required > 1:
            if raw_terminated:
                self._settle_steps += 1
            else:
                self._settle_steps = 0
            terminated = bool(self._settle_steps >= self.settle_steps_required)
            if raw_terminated and not terminated:
                reward -= 10.0
            info["settle_steps"] = self._settle_steps
            info["success"] = terminated
            info["is_success"] = terminated
        else:
            terminated = bool(raw_terminated)

        info["arm_qpos"] = self.get_arm_joint_angles()
        truncated = bool(self.max_episode_steps > 0 and self._elapsed_steps >= self.max_episode_steps)
        return obs, float(reward), terminated, truncated, info

    def render(self) -> np.ndarray | None:
        if self.render_mode != "rgb_array":
            return None
        return self.render_camera()

    def render_camera(self, hide_robot: bool = False) -> np.ndarray:
        """Render an RGB image from ``render_cam``.

        When ``hide_robot=True``, hides Panda visual geoms (group 2) and sites so
        tabletop-only Frame 0 perception/Render+Diff masks remain unoccluded.
        """
        h = self.scene.camera.resolution[1]
        w = self.scene.camera.resolution[0]
        if self._renderer is None:
            if sys.platform == "linux" and "DISPLAY" not in os.environ:
                if "MUJOCO_GL" not in os.environ:
                    os.environ["MUJOCO_GL"] = "egl"
            try:
                self._renderer = mujoco.Renderer(self.model, height=h, width=w)
            except Exception:
                if sys.platform == "linux" and os.environ.get("MUJOCO_GL") != "osmesa":
                    os.environ["MUJOCO_GL"] = "osmesa"
                    self._renderer = mujoco.Renderer(self.model, height=h, width=w)
                else:
                    raise

        scene_opt = None
        if hide_robot:
            scene_opt = mujoco.MjvOption()
            scene_opt.geomgroup[2] = 0
            scene_opt.sitegroup[:] = 0
        self._renderer.update_scene(self.data, camera=self._cam_id, scene_option=scene_opt)
        return self._renderer.render()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    # ------------------------------------------------------------------
    # Observation builder
    # ------------------------------------------------------------------

    def _obs(self) -> np.ndarray:
        parts: list[np.ndarray] = [
            self.get_ee_pos(),
            np.array(
                [
                    self.data.qpos[self._finger_q_L],
                    self.data.qpos[self._finger_q_R],
                ],
                dtype=np.float64,
            ),
        ]

        for bid in self._obj_body_ids:
            parts.append(self.data.xpos[bid].copy())

        for bid in self._obj_body_ids:
            parts.append(self.data.cvel[bid].copy())

        target = self.scene.task.target_position
        if target is not None:
            parts.append(np.array(target, dtype=np.float64))
        else:
            parts.append(np.zeros(3))

        return np.concatenate(parts).astype(np.float32)
