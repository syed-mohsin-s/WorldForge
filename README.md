# WorldForge-RL: Autonomous Video-to-Environment Synthesis

> **Autonomous Synthesis of Validated, Trainable MuJoCo 3.x Gymnasium Environments from Monocular Video & Natural Language Prompts**

[![CI Tests](https://img.shields.io/badge/tests-115%20passed%20(100%25)-brightgreen.svg)]()
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)]()
[![MuJoCo 3.x](https://img.shields.io/badge/mujoco-3.17.0-orange.svg)]()
[![Franka Panda](https://img.shields.io/badge/robot-Franka%20Emika%20Panda%207--DoF-teal.svg)]()
[![Baseten](https://img.shields.io/badge/Baseten-meta--models%2Fmuse--spark--open--1026-violet.svg)]()
[![React 19](https://img.shields.io/badge/frontend-React%2019%20%2B%20Three.js-cyan.svg)]()
[![Docker](https://img.shields.io/badge/docker-ready-blue.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

<p align="center">
  <img src="docs/assets/image.png" alt="WorldForge Studio 2.0 Live Cockpit" width="100%">
</p>
<p align="center">
  <em><b>Figure 1: WorldForge Studio 2.0 Live Cockpit</b> — Interactive Three.js WebGL PBR stage with 7-DoF Franka Emika Panda kinematics, 8-Stage Autonomous Pipeline execution with live SSE streaming, real-time MuJoCo 3.17 Cartesian IK controls, and direct Gymnasium package export.</em>
</p>

---

## What is WorldForge?

**WorldForge** autonomously synthesizes validated, physically grounded **MuJoCo 3.17 Gymnasium RL environments** from uncalibrated monocular tabletop videos or natural language task prompts in under 30 seconds. By automating vision tracking, metric 3D lifting, physical spatial reasoning, MJCF compilation with a **7-DoF Franka Emika Panda** arm, dense reward generation, and multi-gate physics verification, WorldForge turns raw visual demonstrations into trainable manipulation environments.

```
Uncalibrated Video / Prompt  ──►  WorldForge Studio  ──►  Deployable Gymnasium Package (.zip)
   (Real phone video or          (8-stage autonomous        (Franka Panda MJCF + Assets + Gym Env
    task description)             verification pipeline)     + Dense Rewards + PPO Policy)
```

---

## Key Capabilities

- **NVIDIA-Standard Franka Emika Panda Embodiment**: Compiles MuJoCo 3.17 environments with the 7-DoF **Franka Emika Panda + parallel Franka Hand** (standard across NVIDIA `PhysicalAI-Robotics-Manipulation`, `GR00T-X-Embodiment-Sim`, and Isaac Lab, vendored from Apache-2.0 MuJoCo Menagerie). Drives joints in real time via 6D Damped Least Squares Jacobian IK (`mujoco.mj_jacSite`) with nullspace posture regularization behind a unified 4-DoF `[dx, dy, dz, grip_cmd]` Gymnasium interface.
- **Native Python MuJoCo 3.17 Simulation**: Contact dynamics, elliptic friction cones (`condim="4"`), gravity compensation (`gravcomp="1"`), flush fingertip grip pads, and residual PPO policy training execute natively in MuJoCo 3.17, streaming exact link poses (`armTransforms`) directly to Three.js.
- **Baseten Muse Spark Reasoning**: Native integration with `meta-models/muse-spark-open-1026` via Baseten's OpenAI-compatible inference endpoint, streaming live spatial chain-of-thought traces alongside offline deterministic fallbacks.
- **Metric Camera Calibration via A4 SolvePnP**: Detects metric A4 calibration sheets ($0.297\,\text{m} \times 0.210\,\text{m}$ at $z = 0$) in Frame 0 to solve phone camera extrinsics and intrinsics using `cv2.solvePnP`, lifting metric 3D extents via ray-plane intersection.
- **Prompt-Driven Multi-Stacking with CoM Stability**: Synthesizes multi-object stacking towers (`multi_stack`) from user prompts, ordering objects by CoM stability, footprint area, and relative stacking constraints (`"on top of"`).
- **Automated Self-Healing Loop ($N = 4$)**: If Validation Gates 1–4 fail (numerical instability, static drift, zero-variance reward, or Oracle failure), Muse Spark / deterministic repair synthesizes unified AST patches, persists updated `reward_code.py`, and re-verifies the environment.
- **Hardened AST Sandbox & Subprocess Verification**: Restricts generated reward functions to safe mathematical/kinematic operations inside scrubbed environments, guarded by AST allowlisting, POSIX `SIGALRM` timeouts, and reusable single-worker deadline enforcement.
- **Direct Gymnasium Package Export**: Generates a self-contained `.zip` archive bundling the compiled MJCF, all 67 Franka Panda mesh assets, self-healed `reward_code.py`, standalone `WorldForgeStandaloneEnv` (`gym.register`), 10-step velocity settlement checks, and reset randomization.
- **Studio 2.0 Web Interface**: Built with React 19, Vite, Tailwind CSS, and Three.js PBR rendering using a pre-baked multi-material `panda.glb` arm mesh, live SSE stage telemetry, per-tab simulation session isolation, and render-diff mask overlays.

---

## 8-Stage Autonomous Pipeline Architecture

<p align="center">
  <img src="docs/assets/studio_walkthrough.png" alt="WorldForge Studio Pipeline Walkthrough" width="90%">
</p>
<p align="center">
  <em><b>Figure 2: Autonomous Pipeline Walkthrough</b> — End-to-end video ingestion, SAM 3.1 multiplexed tracking, 3D metric lifting with A4 solvePnP calibration, Muse Spark CoM stability reasoning, and self-healing validation gates.</em>
</p>

```
Uncalibrated Monocular Video / Natural Language Prompt
         │
         ▼  (Stage 1: SAM 3.1 Perception)
 4-Tier Tracker: Meta API ──► Custom Endpoint SAM 3.1 ──► Local HuggingFace Transformers ──► Local OpenCV HSV / Sim Fallback
 4px Boundary Erosion, Mask Centroid & Bounding Box Extraction
         │
         ▼  (Stage 2: 3D Metric Lifting & Calibration)
 Pinhole Ray-Plane Homography + A4 Sheet solvePnP Calibration (0.297m x 0.210m)
 RANSAC Table Plane Fitting (z <= 0.01m) + SVD Prismatic/Revolute Joint Axis Fitting
         │
         ▼  (Stage 3: Muse Spark Spatial Reasoning)
 Baseten meta-models/muse-spark-open-1026 ── Physical reasoning & CoM stability ordering
 Material prior mapping (configs/materials.yaml) & Waypoint Oracle synthesis
         │
         ▼  (Stage 4: Scene Graph Synthesis & Grounding)
 Pydantic V2 SceneGraph ── Auto-Snap Elevation Grounding (z = table_z + h/2 + 0.001m)
 Coordinate alignment, relative hierarchy transforms & joint constraint verification
         │
         ▼  (Stage 5: MJCF XML Compilation)
 SceneCompiler ── MuJoCo 3.17 XML with 7-DoF Franka Emika Panda arm (mounted behind breadboard),
 gravcomp="1", ee_site TCP, tight flush fingertip pads (0.0 cm closed / 8.0 cm open), & elliptic cones
         │
         ▼  (Stage 6: Multi-Stage Dense Reward Synthesis)
 Modular Reward Engine ── Dense tanh reach/grasp/lift shaping + 10-step velocity settlement
 AST Security Validator + Scrubbed Subprocess Runtime Verification
         │
         ▼  (Stage 7: 5-Gate Validation & Residual PPO)
 Gate 1: Numerical Stability (500 steps, zero NaNs, |qacc| < 1e6)
 Gate 2: Static Equilibrium (250 steps, drift < 2mm h, < 1mm v across free bodies)
 Gate 3: Reward Variance (sigma > 1e-4, non-degenerate gradient)
 Gate 4: Closed-Loop Waypoint Oracle (6D Jacobian DLS IK tracking along 3D waypoints)
 Gate 5: Residual PPO Smoke Test (SB3 PPO vs equal-horizon random baseline)
 [Self-Healing Loop]: Up to N=4 retries hot-patching broken reward functions on Gate 1–4 failure
         │
         ▼  (Stage 8: Render + Diff Visual Alignment)
 Offscreen MuJoCo EGL/OSMesa Rendering (arm/site geomgroups hidden) vs. Source Masks
 Closed-loop coordinate refinement optimizing Mean Mask IoU (threshold >= 0.60)
         │
         ▼
 Direct Gymnasium Environment Package (.zip) & 4.0s Verification MP4
```

---

## Visual Alignment & Render-Diff Verification (Stage 8)

WorldForge renders the synthesized MuJoCo environment offscreen from the calibrated camera pose (hiding the robot arm's `group="2"`/`group="3"` geoms so tabletop object masks remain unoccluded) and computes pixel-level **Mask IoU** against Frame 0 masks prior to acceptance:

| Golden Scene 1: Pick & Place | Golden Scene 2: Push Obstacle | Golden Scene 3: Articulated Drawer |
|:---:|:---:|:---:|
| <img src="outputs/scene1_pick_place/diff_overlay.png" width="300" alt="Scene 1 Diff Overlay"> | <img src="outputs/scene2_push_obstacle/diff_overlay.png" width="300" alt="Scene 2 Diff Overlay"> | <img src="outputs/scene3_articulated_drawer/diff_overlay.png" width="300" alt="Scene 3 Diff Overlay"> |
| **Mask IoU: 100.0%** *(Arm-Excluded Golden Ref)* | **Mask IoU: 100.0%** *(Arm-Excluded Golden Ref)* | **Mask IoU: 100.0%** *(Arm-Excluded Golden Ref)* |

---

## 5-Gate Validation Suite

Every synthesized environment is subjected to five objective validation gates before acceptance:

| Gate | Verification Target | Pass Criteria | Failure Remediation |
|---|---|---|---|
| **Gate 1** | Numerical Stability & Integration | 500 steps, `timestep=0.002s`, zero NaNs/Infs, $\|qacc\| < 10^6$ | Clamps minimum geom half-sizes to $5.0\,\text{mm}$; triggers self-healing patch |
| **Gate 2** | Static Equilibrium & Penetration | 250 unactuated steps across free bodies, horizontal drift $< 2.0\,\text{mm}$, vertical drift $< 1.0\,\text{mm}$ | Increases free-joint damping ($\beta \ge 1.0$) to eliminate static drift |
| **Gate 3** | Non-Degenerate Reward Variance | 3 exploratory rollouts, standard deviation $\sigma > 10^{-4}$ | Triggers **Self-Healing Loop**: Muse Spark diagnoses failure & applies unified AST patch |
| **Gate 4** | Closed-Loop Waypoint Oracle | Jacobian DLS IK Cartesian control along 3D waypoints reaches terminal goal | Triggers **Self-Healing Loop** or flags kinematic obstruction |
| **Gate 5** | Residual PPO Trainability | Convex residual policy ($\mathbf{u}_{\text{xyz}} = (1 - w)\mathbf{u}_{\text{oracle}} + w \mathbf{u}_{\text{ppo}}$, $w \le 0.08$) beats equal-horizon random baseline | Diagnostics log; flags reward shaping bounds or prompts policy retraining |

---

## Benchmark Environments & Dynamic Synthesis

WorldForge provides pre-calibrated golden benchmarks for core manipulation primitives (Scenes 1–3), alongside dynamic prompt-driven multi-object stacking synthesis:

| Benchmark Target | Task Type | Manipulated Object | Distractors / Articulation | Waypoints | Objective |
|---|---|---|---|---|---|
| **Scene 1: Pick & Place** *(Golden Preset)* | `pick_and_place` | $5\times 5\times 5\,\text{cm}$ Red Cube | Optical Breadboard, $\varnothing 8\times 1\,\text{cm}$ Wooden Coaster | 7 Waypoints | Grasp cube at $(15, 0)\,\text{cm}$, lift $14\,\text{cm}$, place on coaster at $(-15, 10)\,\text{cm}$ |
| **Scene 2: Push Obstacle** *(Golden Preset)* | `push_to_target` | $\varnothing 4\times 8\,\text{cm}$ Blue Cylinder | $6\times 6\times 12\,\text{cm}$ Metal Box, Rubber Marker | 6 Waypoints | Pre-pose, navigate around metal obstacle, push cylinder to target marker |
| **Scene 3: Articulated Drawer** *(Golden Preset)* | `articulate_joint` | $20\times 1\times 12\,\text{cm}$ Drawer Panel | $24\times 20\times 16\,\text{cm}$ Cabinet, Prismatic Slide | 5 Waypoints | Approach handle, hook gripper, pull drawer open $10\,\text{cm}$ along $-Y$ axis |
| **Multi-Object Stacking** *(Prompt-Driven)* | `multi_stack` | 3 Geometric Objects (Cube / Prism) | Tabletop workspace | 16 Waypoints | Order objects by CoM stability, grasp, lift, and stack sequentially into a stable tower |

---

## Direct Gymnasium Package Export

Clicking **Export Gym (.zip)** in Studio 2.0 generates a self-contained Python package with all Franka Emika Panda meshes bundled for offline execution:

```
worldforge_scene1_pick_place_gym_pkg.zip (root: scene1_pick_place/)
├── assets/              # Bundled Franka Emika Panda OBJ/STL visual & collision meshes (67 files)
├── environment.xml      # Compiled MuJoCo 3.17 MJCF with 7-DoF Panda arm & scene objects
├── scene_graph.json     # Declarative SceneGraph specification
├── reward_code.py       # Standalone dense reward function (includes any self-healed patch)
├── run_standalone.py    # Self-contained Gymnasium env (6D DLS IK) + test rollout script
├── requirements.txt     # Minimal dependencies (mujoco, gymnasium, numpy)
└── README.md            # Quickstart documentation & sample usage
```

### Using the Exported Package

```python
import gymnasium as gym
import run_standalone  # Auto-registers WorldForge-{scene_id}-v0

# Initialize environment with optional reset domain randomization
env = gym.make("WorldForge-pick_place_cube-v0", randomize_reset=True)
obs, info = env.reset(seed=42)

for step in range(400):
    action = env.action_space.sample()  # 4-DoF [dx, dy, dz, grip_cmd]
    obs, reward, terminated, truncated, info = env.step(action)
    
    if terminated or truncated:
        print(f"Episode completed at step {step} with reward {reward:.2f}")
        break

env.close()
```

---

## Repository Structure

```text
WorldForge-RL/
├── configs/
│   ├── materials.yaml                  # Physical density, friction & PBR material properties
│   └── scenes/
│       ├── scene1_pick_place.json      # Golden Scene 1 specification
│       ├── scene2_push_obstacle.json   # Golden Scene 2 specification
│       └── scene3_articulated_drawer.json # Golden Scene 3 specification
├── docs/
│   └── assets/                         # Studio 2.0 screenshots & walkthrough visual assets
├── src/
│   ├── api/
│   │   └── server.py                   # FastAPI REST, SSE streaming, session LRU & Gym ZIP export
│   ├── pipeline.py                     # 8-Stage end-to-end master orchestrator
│   ├── schema/
│   │   └── scene_graph.py              # Pydantic V2 models, physical grounding & validation
│   ├── perception/
│   │   ├── sam_tracker.py              # SAM 3.1 4-tier tracking & 4px boundary erosion
│   │   ├── lift_3d.py                  # A4 solvePnP calibration, RANSAC table & SVD axis fitting
│   │   └── spark_reasoner.py           # Baseten Muse Spark reasoner & CoM stability logic
│   ├── compiler/
│   │   ├── assets/franka_panda/        # Vendored Apache-2.0 Menagerie Franka Emika Panda MJCF & meshes
│   │   ├── mjcf_builder.py             # Deterministic SceneGraph + Franka Panda MJCF compiler
│   │   ├── base_env.py                 # WorldForgeEnv (4-DoF Cartesian DLS IK over 7-DoF Panda)
│   │   └── generated_reward.py         # Modular multi-stage dense rewards & settlement checks
│   ├── validation/
│   │   ├── gates.py                    # Physics Validation Gates 1–5
│   │   ├── ppo_runner.py               # ResidualOracleEnv, SB3 PPO trainer & evaluation curves
│   │   └── repair_loop.py              # AST sandbox, subprocess smoke test & 4-try self-healing
│   ├── render_diff/
│   │   └── mask_iou.py                 # Arm-excluded offscreen MuJoCo rendering & Mask IoU fitting
│   └── sandbox/
│       └── modal_executor.py           # Modal cloud runner & cost accounting
├── frontend/                           # Studio 2.0 cockpit (React 19, Vite, Tailwind, Three.js)
│   ├── public/assets/franka_panda/
│   │   └── panda.glb                   # Pre-baked multi-material Franka Panda PBR arm GLB
│   └── src/
│       ├── App.tsx                     # 3-Pane Studio cockpit & pipeline telemetry viewer
│       ├── components/
│       │   └── SceneCanvas.tsx         # Interactive Three.js WebGL optical breadboard & Panda arm
│       └── engine/
│           └── worldforge.ts           # Unified API/SSE client, MATERIAL_DB & SimState contract
├── outputs/                            # Rollout MP4s, masks, and render-diff comparison assets
├── scripts/
│   ├── generate_previews.py            # Headless asset regeneration for golden scenes
│   └── e2e_verify.cjs                  # Headless Playwright browser end-to-end verification
├── Dockerfile                          # Multi-stage production container (Node 20 + Python 3.12 + uv)
├── docker-compose.yml                  # Docker Compose stack (EGL default, volume mounts & healthcheck)
├── requirements.txt                    # Top-level Python dependency specification
├── requirements.lock                   # Hermetic lockfile (compiled via uv)
├── run_demo.py                         # Unified launcher for FastAPI backend + Vite frontend
├── start_studio.ps1                    # Native Windows PowerShell one-click launcher
└── tests/
    ├── test_phase1.py                  # Phase 1: Schema, Franka MJCF Builder, Jacobian IK BaseEnv
    ├── test_phase2.py                  # Phase 2: Dense Rewards, Gates 1–5, Self-Healing, AST Sandbox
    ├── test_phase3.py                  # Phase 3: SAM 3.1 Tracking, A4 solvePnP, 3D Lifting, SVD Axis
    ├── test_phase4.py                  # Phase 4: Render + Diff Mask IoU, Modal Sandbox Accounting
    └── test_phase5.py                  # Phase 5: Baseten Live Synthesis, SSE Streaming, API Endpoints
```

---

## Quickstart Guide

### Prerequisites
- **Python 3.12**
- **Node.js 18+** & `npm`
- Windows 10/11, macOS, or Linux (Ubuntu 22.04+)

### 1. Environment Setup

#### Option A: Setup with `uv` (Recommended)
```bash
# Clone the repository
git clone https://github.com/syed-mohsin-s/WorldForge.git
cd WorldForge

# Create and activate virtual environment
uv venv .venv
# On Windows:
.\.venv\Scripts\Activate.ps1
# On Linux / macOS:
source .venv/bin/activate

# Install deterministic dependencies
uv pip sync requirements.lock
```

#### Option B: Standard Python `venv` + `pip`
```bash
python -m venv .venv
# On Windows:
.\.venv\Scripts\Activate.ps1
# On Linux / macOS:
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Configure Credentials

Create a `.env` file from `.env.example`:

```bash
cp .env.example .env
```

Edit `.env` with your API credentials (all components fall back to deterministic local heuristics and offline execution if keys are not set):

```env
# Baseten Inference API
BASETEN_API_KEY="your_baseten_api_key_here"
BASETEN_BASE_URL="https://inference.baseten.co/v1"
BASETEN_MODEL="meta-models/muse-spark-open-1026"

# Meta Model API
META_API_KEY="your_meta_api_key_here"
META_SAM_API_URL=""

# SAM 3.1 Custom / Local Endpoints
SAM31_ENDPOINT_URL=""
SAM31_LOCAL_HF="false"

# Modal Cloud Sandbox
MODAL_TOKEN_ID=""
MODAL_TOKEN_SECRET=""
```

### 3. Build Frontend

```bash
cd frontend
npm install
npm run lint
npm run build
cd ..
```

### 4. Launch WorldForge Studio 2.0

Run the combined backend and frontend servers:

```bash
# Cross-platform launcher:
python run_demo.py

# Or on Windows via PowerShell:
.\start_studio.ps1
```

Once started:
- **WorldForge Studio 2.0**: [http://localhost:5173](http://localhost:5173)
- **FastAPI Interactive Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)

---

## Verification & Testing

The test suite covers all 5 phases of the system with **115 integration and unit tests**:

```bash
# Run the complete test suite:
pytest tests/ -v

# Run specific phase tests:
pytest tests/test_phase1.py -v   # Schema, Franka Panda MJCF Builder & DLS IK BaseEnv
pytest tests/test_phase2.py -v   # Physics Gates, AST Sandbox & Self-Healing Loop
pytest tests/test_phase3.py -v   # SAM 3.1 & 3D Metric Lifting
pytest tests/test_phase4.py -v   # Render + Diff & Modal Sandbox
pytest tests/test_phase5.py -v   # Baseten Reasoner, SSE Streaming & API Endpoints
```

### Headless Browser End-to-End Verification
```bash
node scripts/e2e_verify.cjs
```

---

## Docker Deployment

WorldForge includes a multi-stage Dockerfile with headless EGL rendering (with automatic OSMesa fallback):

```bash
# Build and start via Docker Compose:
docker compose up --build

# Run in background:
docker compose up -d
```

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details. Vendored Google DeepMind MuJoCo Menagerie Franka Emika Panda model assets under [src/compiler/assets/franka_panda/](src/compiler/assets/franka_panda/LICENSE) remain licensed under the Apache-2.0 License.
