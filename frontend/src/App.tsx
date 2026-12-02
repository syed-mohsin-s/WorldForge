/**
 * WorldForge Studio 2.0 — Main Application Cockpit
 */

import React, { useEffect, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  Box,
  Check,
  CheckCircle2,
  Clock,
  Copy,
  Cpu,
  DollarSign,
  Download,
  Eye,
  Layers,
  Play,
  RefreshCw,
  ShieldCheck,
  Terminal,
  Upload,
  Video,
  X,
  Zap,
} from 'lucide-react';
import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { SceneCanvas } from './components/SceneCanvas';
import {
  API_BASE,
  MATERIAL_DB,
  computeHalfHeight,
  createDefaultSimState,
  fetchSceneDetails,
  fetchScenes,
  fetchSimTrajectory,
  fetchSystemStatus,
  resetSimulation,
  stepSimulation,
  streamPipeline,
  uploadTabletopVideo,
} from './engine/worldforge';
import type {
  CostTelemetry,
  GateResult,
  MaterialSpec,
  PipelineRunResult,
  PipelineStageEvent,
  PpoResults,
  RenderDiffResults,
  SceneGraph,
  SceneMeta,
  SceneObject,
  SimState,
  SystemStatus,
} from './engine/worldforge';

export { MATERIAL_DB, computeHalfHeight };
export type { MaterialSpec, SceneGraph, SceneObject, SimState };

// ─────────────────────────────────────────────────────────────────────────────
// Main WorldForge Studio 2.0 Application
// ─────────────────────────────────────────────────────────────────────────────

const STAGES = [
  { id: 1, name: 'SAM 3.1', desc: '4px Boundary Erosion', isAi: true },
  { id: 2, name: '3D Lift', desc: 'RANSAC Plane + SVD', isAi: false },
  { id: 3, name: 'Muse Spark', desc: 'meta-models/muse-spark-open-1026', isAi: true },
  { id: 4, name: 'Scene Graph', desc: 'Pydantic V2 Auto-Snap', isAi: false },
  { id: 5, name: 'MJCF Builder', desc: 'MuJoCo 3.17 XML', isAi: false },
  { id: 6, name: 'Muse Code', desc: 'Dense Reward Synthesis', isAi: true },
  { id: 7, name: 'Validation & PPO', desc: 'Gates 1–5 + SB3 Rollout', isAi: false },
  { id: 8, name: 'Render + Diff', desc: 'Mask IoU Refinement', isAi: false },
];

const DEFAULT_SCENES: SceneMeta[] = [
  {
    scene_id: 'pick_place_cube',
    file_id: 'scene1_pick_place',
    file_name: 'scene1_pick_place.json',
    task_type: 'pick_and_place',
    description: 'Pick up the red cube and place it on the wooden coaster.',
    num_objects: 2,
    objects: [],
    table_z: 0.0,
    has_articulated_joint: false,
  },
  {
    scene_id: 'push_obstacle',
    file_id: 'scene2_push_obstacle',
    file_name: 'scene2_push_obstacle.json',
    task_type: 'push_to_target',
    description: 'Push the blue cylinder around or through the metal obstacle to the target zone.',
    num_objects: 3,
    objects: [],
    table_z: 0.0,
    has_articulated_joint: false,
  },
  {
    scene_id: 'articulated_drawer',
    file_id: 'scene3_articulated_drawer',
    file_name: 'scene3_articulated_drawer.json',
    task_type: 'articulate_joint',
    description: 'Grasp the drawer handle and pull the drawer open by 10 cm.',
    num_objects: 3,
    objects: [],
    table_z: 0.0,
    has_articulated_joint: true,
  },
];

const DEFAULT_FALLBACK_SCENE: SceneGraph = {
  scene_id: 'pick_place_cube',
  table_z: 0.0,
  camera: {
    pos: [0.6, -0.6, 0.8],
    lookat: [0.0, 0.0, 0.05],
    fovy: 45.0,
    resolution: [640, 480],
  },
  objects: [
    {
      id: 'red_cube',
      label: 'red plastic cube',
      primitive: 'box',
      size: [0.025, 0.025, 0.025],
      position: [0.15, 0.0, 0.026],
      quaternion: [1, 0, 0, 0],
      material: 'plastic',
      is_static: false,
      joint: { type: 'free', axis: [0, 0, 1], damping: 0.5, is_prior_guess: false },
      parent_id: null,
    },
    {
      id: 'target_coaster',
      label: 'wooden coaster (target zone)',
      primitive: 'cylinder',
      size: [0.04, 0.005],
      position: [-0.15, 0.1, 0.006],
      quaternion: [1, 0, 0, 0],
      material: 'wood',
      is_static: true,
      joint: { type: 'fixed', axis: [0, 0, 1], damping: 0.5, is_prior_guess: false },
      parent_id: null,
    },
  ],
  task: {
    task_type: 'pick_and_place',
    description: 'Pick up the red cube and place it on the wooden coaster.',
    manipulated_object_id: 'red_cube',
    target_position: [-0.15, 0.1, 0.035],
    target_joint_delta: null,
    waypoints: [
      [0.15, 0.0, 0.14, 1.0],
      [0.15, 0.0, 0.052, 1.0],
      [0.15, 0.0, 0.052, -1.0],
      [0.15, 0.0, 0.14, -1.0],
      [-0.15, 0.1, 0.14, -1.0],
      [-0.15, 0.1, 0.06, -1.0],
      [-0.15, 0.1, 0.06, 1.0],
    ],
  },
};

function formatGateMetrics(gateNum: number, gateInfo: GateResult | undefined, fallbackDesc: string): string {
  if (!gateInfo) return fallbackDesc;
  if (gateInfo.passed === false) {
    return gateInfo.reason || gateInfo.error || fallbackDesc;
  }
  if (gateInfo.skipped) {
    return 'Skipped in repair loop (executed in Stage 7 PPO)';
  }
  if (gateNum === 1 && typeof gateInfo.max_qacc === 'number') {
    return `500 Steps · Zero NaNs · max |qacc|=${gateInfo.max_qacc.toFixed(1)}`;
  }
  if (
    gateNum === 2 &&
    typeof gateInfo.max_horiz_drift === 'number' &&
    typeof gateInfo.max_vert_drift === 'number'
  ) {
    return `250 Steps · Drift h=${(gateInfo.max_horiz_drift * 1000).toFixed(2)}mm · v=${(gateInfo.max_vert_drift * 1000).toFixed(2)}mm`;
  }
  if (gateNum === 3 && typeof gateInfo.reward_std === 'number') {
    const randStr =
      typeof gateInfo.mean_random_return === 'number'
        ? ` · Rand=${gateInfo.mean_random_return.toFixed(2)}`
        : '';
    return `σ=${gateInfo.reward_std.toFixed(4)}${randStr}`;
  }
  if (gateNum === 4) {
    const ret = gateInfo.total_return ?? gateInfo.total_reward;
    if (typeof ret === 'number') {
      return `Closed-Loop Return=${ret.toFixed(2)}${gateInfo.terminated ? ' (Goal Reached)' : ''}`;
    }
  }
  if (gateNum === 5 && typeof gateInfo.ppo_mean_return === 'number') {
    const stepsLabel = gateInfo.timesteps ? `${gateInfo.timesteps}-Step` : 'PPO';
    const randPart =
      typeof gateInfo.random_return === 'number' ? ` vs Rand=${gateInfo.random_return.toFixed(2)}` : '';
    return `${stepsLabel} · PPO=${gateInfo.ppo_mean_return.toFixed(2)}${randPart}`;
  }
  return fallbackDesc;
}

export function App() {
  const [scenes, setScenes] = useState<SceneMeta[]>(DEFAULT_SCENES);
  const [selectedSceneId, setSelectedSceneId] = useState<string>('scene1_pick_place');
  const [provider, setProvider] = useState<string>('auto');
  const [injectFault, setInjectFault] = useState<boolean>(false);
  const [userPrompt, setUserPrompt] = useState<string>('');
  const [status, setStatus] = useState<SystemStatus | null>(null);

  // Video Upload State for Stage 1 SAM 3.1 Perception
  const [uploadedVideoName, setUploadedVideoName] = useState<string | null>(null);
  const [uploadedVideoPath, setUploadedVideoPath] = useState<string | null>(null);
  const [isUploadingVideo, setIsUploadingVideo] = useState<boolean>(false);
  const videoInputRef = useRef<HTMLInputElement | null>(null);

  // View switch: Pipeline Studio vs Interactive 3D Workbench
  const [currentView, setCurrentView] = useState<'studio' | 'workbench'>('studio');

  // Video view mode: PPO vs Oracle vs Raw Masks
  const [videoMode, setVideoMode] = useState<'ppo' | 'oracle' | 'raw'>('ppo');

  // 3D Workbench State
  const [activeSceneGraph, setActiveSceneGraph] = useState<SceneGraph>(DEFAULT_FALLBACK_SCENE);
  const [simState, setSimState] = useState<SimState>(() => createDefaultSimState(DEFAULT_FALLBACK_SCENE));
  const [rewardHistory, setRewardHistory] = useState<SimState[]>([]);
  const [isSimPlaying, setIsSimPlaying] = useState<boolean>(false);
  const playTimerRef = useRef<number | null>(null);
  const playNonceRef = useRef<number>(0);

  // Execution state
  const [isRunning, setIsRunning] = useState<boolean>(false);
  const [activeStage, setActiveStage] = useState<number | null>(null);
  const [completedStages, setCompletedStages] = useState<number[]>([]);
  const [stageTimings, setStageTimings] = useState<Record<string, number>>({});
  const [liveReasoning, setLiveReasoning] = useState<string>('');
  const [liveMjcfXml, setLiveMjcfXml] = useState<string>('');
  const [liveRewardCode, setLiveRewardCode] = useState<string>('');
  const [liveLiftInfo, setLiveLiftInfo] = useState<{ table_z?: number; lift_mode?: string } | null>(null);
  const [liveRenderDiff, setLiveRenderDiff] = useState<RenderDiffResults | null>(null);
  const [livePpoResults, setLivePpoResults] = useState<PpoResults | null>(null);
  const [liveCostTelemetry, setLiveCostTelemetry] = useState<CostTelemetry | null>(null);
  const [runResult, setRunResult] = useState<PipelineRunResult | null>(null);
  const [liveSamProvider, setLiveSamProvider] = useState<string>('');
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Self-Healing Telemetry State
  const [selfHealingRetries, setSelfHealingRetries] = useState<number>(0);
  const [repairDiff, setRepairDiff] = useState<string>('');
  const [liveGateResults, setLiveGateResults] = useState<Record<string, GateResult>>({});

  // Inspector tab: Reasoning, Scene Graph, MJCF XML, Reward Code
  const [activeTab, setActiveTab] = useState<'reasoning' | 'scenegraph' | 'mjcf' | 'reward'>('reasoning');
  const [copied, setCopied] = useState<boolean>(false);

  // Preview Asset Cache-Busting Timestamp
  const [previewTimestamp, setPreviewTimestamp] = useState<number>(Date.now());

  // Real-time timers & SSE cleanup
  const [elapsedSeconds, setElapsedSeconds] = useState<number>(0);
  const timerRef = useRef<number | null>(null);
  const sseCloseRef = useRef<(() => void) | null>(null);
  const reasoningEndRef = useRef<HTMLDivElement | null>(null);

  // Initial fetch of system telemetry and scene catalog (simulation reset handled by [selectedSceneId])
  useEffect(() => {
    let cancelled = false;
    fetchSystemStatus()
      .then((st) => {
        if (!cancelled) setStatus(st);
      })
      .catch(console.error);
    fetchScenes()
      .then((scs) => {
        if (cancelled) return;
        setScenes(scs);
        if (scs.length > 0) {
          const hasCurrent = scs.some((s) => (s.file_id || s.scene_id) === selectedSceneId);
          if (!hasCurrent) {
            setSelectedSceneId(scs[0].file_id || scs[0].scene_id);
          }
        }
      })
      .catch(console.error);
    return () => {
      cancelled = true;
    };
  }, []);

  // Sync active SceneGraph, clear stale cross-scene telemetry, and reset MuJoCo simulation
  useEffect(() => {
    let cancelled = false;
    playNonceRef.current += 1;
    if (playTimerRef.current) {
      clearInterval(playTimerRef.current);
      playTimerRef.current = null;
    }
    setIsSimPlaying(false);
    setPreviewTimestamp(Date.now());

    if (runResult && runResult.scene_id !== selectedSceneId) {
      setRunResult(null);
      setActiveStage(null);
      setCompletedStages([]);
      setStageTimings({});
      setLiveReasoning('');
      setLiveMjcfXml('');
      setLiveRewardCode('');
      setLiveLiftInfo(null);
      setLiveRenderDiff(null);
      setLivePpoResults(null);
      setLiveCostTelemetry(null);
      setLiveSamProvider('');
      setSelfHealingRetries(0);
      setRepairDiff('');
      setLiveGateResults({});
      setElapsedSeconds(0);
      setErrorMsg(null);
    }

    fetchSceneDetails(selectedSceneId)
      .then((sg) => {
        if (cancelled) return null;
        setActiveSceneGraph(sg);
        return resetSimulation(selectedSceneId);
      })
      .then((realSimState) => {
        if (cancelled || !realSimState) return;
        setSimState(realSimState);
        setRewardHistory([realSimState]);
      })
      .catch((err) => {
        if (!cancelled) {
          console.warn('Could not sync with backend simulation:', err);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [selectedSceneId]);

  useEffect(() => {
    if (reasoningEndRef.current) {
      reasoningEndRef.current.scrollIntoView({ behavior: 'smooth' });
    }
  }, [liveReasoning]);

  // Clean up playback timer, run timer, and SSE on unmount
  useEffect(() => {
    return () => {
      if (playTimerRef.current) clearInterval(playTimerRef.current);
      if (timerRef.current) clearInterval(timerRef.current);
      if (sseCloseRef.current) sseCloseRef.current();
    };
  }, []);

  const handleVideoFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setIsUploadingVideo(true);
    setErrorMsg(null);
    try {
      const resp = await uploadTabletopVideo(file);
      setUploadedVideoName(resp.filename || file.name);
      setUploadedVideoPath(resp.video_path || resp.video_url);
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Video upload failed';
      setUploadedVideoName(null);
      setUploadedVideoPath(null);
      setErrorMsg(msg);
    } finally {
      setIsUploadingVideo(false);
      if (videoInputRef.current) {
        videoInputRef.current.value = '';
      }
    }
  };

  const handleClearUploadedVideo = () => {
    setUploadedVideoName(null);
    setUploadedVideoPath(null);
  };

  const handleRunPipeline = () => {
    if (sseCloseRef.current) {
      sseCloseRef.current();
      sseCloseRef.current = null;
    }
    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }

    setIsRunning(true);
    setRunResult(null);
    setLiveSamProvider('');
    setActiveStage(1);
    setCompletedStages([]);
    setStageTimings({});
    setLiveReasoning('');
    setLiveMjcfXml('');
    setLiveRewardCode('');
    setLiveLiftInfo(null);
    setLiveRenderDiff(null);
    setLivePpoResults(null);
    setLiveCostTelemetry(null);
    setErrorMsg(null);
    setElapsedSeconds(0);
    setSelfHealingRetries(0);
    setRepairDiff('');
    setLiveGateResults({});

    const startT = Date.now();
    timerRef.current = window.setInterval(() => {
      setElapsedSeconds(Math.round((Date.now() - startT) / 100) / 10);
    }, 100);

    const targetSceneId = selectedSceneId;
    sseCloseRef.current = streamPipeline(
      {
        scene_id: targetSceneId,
        inject_fault: injectFault,
        provider,
        quick_ppo: true,
        video_path: uploadedVideoPath,
        task_prompt: userPrompt,
      },
      (ev: PipelineStageEvent) => {
        if (typeof ev.stage === 'number') {
          setActiveStage(ev.stage);
          if (ev.status === 'completed') {
            setCompletedStages((prev) => Array.from(new Set([...prev, ev.stage as number])));
            if (typeof ev.duration_s === 'number') {
              setStageTimings((prev) => ({ ...prev, [String(ev.stage)]: ev.duration_s! }));
            }
            if (ev.sam_provider_used) {
              setLiveSamProvider(ev.sam_provider_used);
            }
            if (ev.stage === 1 || ev.stage === 7 || ev.stage === 8) {
              setPreviewTimestamp(Date.now());
            }
          }
          if (ev.stage_timings) {
            setStageTimings((prev) => ({ ...prev, ...ev.stage_timings }));
          }
          if (ev.lift_mode !== undefined || ev.table_z !== undefined) {
            setLiveLiftInfo((prev) => ({
              table_z: ev.table_z ?? prev?.table_z,
              lift_mode: ev.lift_mode ?? prev?.lift_mode,
            }));
          }
          if (ev.chunk) {
            setLiveReasoning((prev) => prev + ev.chunk);
          }
          if (ev.reasoning_trace) {
            setLiveReasoning(ev.reasoning_trace);
          }
          if (ev.scene_graph) {
            setActiveSceneGraph(ev.scene_graph);
          }
          if (ev.mjcf_xml) {
            setLiveMjcfXml(ev.mjcf_xml);
          }
          if (ev.reward_code) {
            setLiveRewardCode(ev.reward_code);
          }
          if (ev.status === 'self_healing') {
            if (ev.repair_attempt) setSelfHealingRetries(ev.repair_attempt);
            if (ev.gate_results) setLiveGateResults(ev.gate_results);
            if (ev.repair_diff) {
              setRepairDiff(ev.repair_diff);
              setActiveTab('reward');
            }
          }
          if (ev.gate_results) {
            setLiveGateResults(ev.gate_results);
          }
          if (ev.repair_diff) {
            setRepairDiff(ev.repair_diff);
          }
          if (ev.repair_attempts && ev.repair_attempts > 1) {
            setSelfHealingRetries(ev.repair_attempts);
          }
          if (typeof ev.ppo_eval_mean_return === 'number' || ev.learning_curve?.length) {
            setLivePpoResults({
              eval_mean_return: ev.ppo_eval_mean_return ?? 0,
              eval_std_return: 0,
              learning_curve: ev.learning_curve ?? [],
              video_url: ev.video_url || `/outputs/${targetSceneId}/rollout.mp4`,
              oracle_video_url: ev.oracle_video_url || `/outputs/${targetSceneId}/oracle_rollout.mp4`,
            });
          }
          if (typeof ev.mean_iou === 'number') {
            setLiveRenderDiff({
              initial_mean_iou: ev.initial_mean_iou,
              mean_iou: ev.mean_iou,
              per_object_iou: ev.per_object_iou,
              passed: ev.passed ?? ev.mean_iou >= 0.6,
              refined: ev.refined,
              iterations_used: ev.iterations_used,
              overlay_url: ev.overlay_url || `/outputs/${targetSceneId}/diff_overlay.png`,
              masks_url: ev.masks_url || ev.masks_image_url || `/outputs/${targetSceneId}/frame0_masks.png`,
            });
          }
          if (ev.cost_telemetry) {
            setLiveCostTelemetry(ev.cost_telemetry);
          }
        } else if ((ev.stage === 'complete' || ev.stage === 'done') && ev.summary) {
          const summary = ev.summary;
          setRunResult(summary);
          setActiveSceneGraph(summary.scene_graph);
          setStageTimings((prev) => ({ ...prev, ...(summary.stage_timings || {}) }));
          if (summary.sam_provider_used) setLiveSamProvider(summary.sam_provider_used);
          if (summary.reasoning_trace) setLiveReasoning(summary.reasoning_trace);
          if (summary.mjcf_xml) setLiveMjcfXml(summary.mjcf_xml);
          if (summary.reward_code) setLiveRewardCode(summary.reward_code);
          if (summary.render_diff) setLiveRenderDiff(summary.render_diff);
          if (summary.ppo_results) setLivePpoResults(summary.ppo_results);
          if (summary.cost_telemetry) setLiveCostTelemetry(summary.cost_telemetry);
          setLiveGateResults(summary.gate_results);
          if (summary.repair_diff) setRepairDiff(summary.repair_diff);
          if (summary.repair_attempts && summary.repair_attempts > 1) {
            setSelfHealingRetries(summary.repair_attempts);
          }
          setPreviewTimestamp(Date.now());
          resetSimulation(targetSceneId)
            .then((st) => {
              setSimState(st);
              setRewardHistory([st]);
            })
            .catch(() => {
              setSimState(createDefaultSimState(summary.scene_graph));
            });
          setCompletedStages([1, 2, 3, 4, 5, 6, 7, 8]);
          setActiveStage(null);
          setIsRunning(false);
          sseCloseRef.current = null;
          if (timerRef.current) {
            clearInterval(timerRef.current);
            timerRef.current = null;
          }
        } else if (ev.stage === 'error') {
          setErrorMsg(ev.error || 'Pipeline execution failed');
          setActiveStage(null);
          setIsRunning(false);
          sseCloseRef.current = null;
          if (timerRef.current) {
            clearInterval(timerRef.current);
            timerRef.current = null;
          }
        }
      },
      (err) => {
        console.error('SSE Error', err);
        setErrorMsg('Network error connecting to FastAPI backend');
        setActiveStage(null);
        setIsRunning(false);
        sseCloseRef.current = null;
        if (timerRef.current) {
          clearInterval(timerRef.current);
          timerRef.current = null;
        }
      },
      () => {
        setIsRunning(false);
        sseCloseRef.current = null;
        if (timerRef.current) {
          clearInterval(timerRef.current);
          timerRef.current = null;
        }
      },
    );
  };

  const handleCopy = (text: string) => {
    navigator.clipboard.writeText(text);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  // ── Real MuJoCo 3.17 Physics Backend Simulation Handlers ─────────
  const handleManualAction = (action: [number, number, number, number]) => {
    stepSimulation(selectedSceneId, action)
      .then((nextState) => {
        setSimState(nextState);
        setRewardHistory((h) => [...h.slice(-150), nextState]);
      })
      .catch((err) => console.error('MuJoCo sim step error:', err));
  };

  const handleToggleSimPlay = () => {
    if (isSimPlaying) {
      playNonceRef.current += 1;
      if (playTimerRef.current) {
        clearInterval(playTimerRef.current);
        playTimerRef.current = null;
      }
      setIsSimPlaying(false);
    } else {
      const nonce = ++playNonceRef.current;
      setIsSimPlaying(true);
      fetchSimTrajectory(selectedSceneId, activeSceneGraph.task.task_type === 'multi_stack' ? 220 : 120)
        .then((traj) => {
          if (playNonceRef.current !== nonce) return;
          if (!traj.length) {
            setIsSimPlaying(false);
            return;
          }
          let wpIdx = 0;
          playTimerRef.current = window.setInterval(() => {
            if (playNonceRef.current !== nonce || wpIdx >= traj.length) {
              if (playTimerRef.current) {
                clearInterval(playTimerRef.current);
                playTimerRef.current = null;
              }
              setIsSimPlaying(false);
              return;
            }
            const st = traj[wpIdx++];
            setSimState(st);
            setRewardHistory((h) => [...h.slice(-150), st]);
          }, 33);
        })
        .catch((err) => {
          console.error('Trajectory playback error:', err);
          if (playNonceRef.current === nonce) setIsSimPlaying(false);
        });
    }
  };

  const handleResetSim = () => {
    playNonceRef.current += 1;
    if (playTimerRef.current) {
      clearInterval(playTimerRef.current);
      playTimerRef.current = null;
    }
    setIsSimPlaying(false);
    resetSimulation(selectedSceneId)
      .then((st) => {
        setSimState(st);
        setRewardHistory([st]);
      })
      .catch(() => {
        setSimState(createDefaultSimState(activeSceneGraph));
        setRewardHistory([]);
      });
  };

  const handleStepOracleEnd = () => {
    playNonceRef.current += 1;
    if (playTimerRef.current) {
      clearInterval(playTimerRef.current);
      playTimerRef.current = null;
    }
    setIsSimPlaying(false);
    fetchSimTrajectory(selectedSceneId, activeSceneGraph.task.task_type === 'multi_stack' ? 220 : 120)
      .then((traj) => {
        if (traj.length > 0) {
          const finalState = traj[traj.length - 1];
          setSimState(finalState);
          setRewardHistory(traj);
        }
      })
      .catch(console.error);
  };

  const activeRunResult = runResult && runResult.scene_id === selectedSceneId ? runResult : null;
  const activeRenderDiff = activeRunResult?.render_diff ?? liveRenderDiff;
  const activePpoResults = activeRunResult?.ppo_results ?? livePpoResults;
  const activeCost = activeRunResult?.cost_telemetry ?? liveCostTelemetry;
  const totalTime = activeRunResult ? activeRunResult.total_duration_s : elapsedSeconds;
  const currentIoU = activeRenderDiff ? Math.round(activeRenderDiff.mean_iou * 1000) / 10 : null;

  const displayedSceneGraph = activeRunResult?.scene_graph ?? (completedStages.includes(4) ? activeSceneGraph : null);
  const displayedMjcf = activeRunResult?.mjcf_xml || liveMjcfXml;
  const displayedReward = activeRunResult?.reward_code || liveRewardCode;
  const reasoningModelLabel =
    provider === 'meta'
      ? 'muse-spark-1.2'
      : provider === 'local'
        ? 'deterministic-local'
        : 'muse-spark-open-1026';

  return (
    <div className="min-h-screen bg-zinc-950 text-zinc-100 flex flex-col font-sans selection:bg-emerald-500/20">
      {/* ──────────────────────────────────────────────────────────── */}
      {/* Top Header: Telemetry + View Switcher + Self-Healing Status   */}
      {/* ──────────────────────────────────────────────────────────── */}
      <header className="border-b border-zinc-800/80 bg-zinc-950/90 backdrop-blur px-6 py-3 sticky top-0 z-50 flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <div className="h-8 w-8 rounded-lg bg-zinc-900 border border-zinc-700/80 flex items-center justify-center text-zinc-100 shadow-sm">
            <Layers className="h-4 w-4 text-zinc-200" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <span className="font-semibold tracking-tight text-white text-sm">WorldForge</span>
              <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-zinc-900 border border-zinc-800 text-zinc-400">
                v2.0
              </span>
            </div>
            <p className="text-[11px] text-zinc-400 font-normal">Autonomous MuJoCo RL Environment Synthesis</p>
          </div>
        </div>

        {/* View Switcher: Studio vs 3D Workbench */}
        <div className="flex items-center rounded-lg bg-zinc-900 p-0.5 border border-zinc-800">
          <button
            onClick={() => setCurrentView('studio')}
            className={`px-3 py-1 rounded-md text-xs transition-colors cursor-pointer flex items-center gap-1.5 ${
              currentView === 'studio'
                ? 'bg-zinc-800 text-zinc-100 font-medium border border-zinc-700/60 shadow-sm'
                : 'text-zinc-400 hover:text-zinc-200'
            }`}
          >
            <Zap className="h-3.5 w-3.5 text-zinc-400" />
            <span>Pipeline Studio</span>
          </button>
          <button
            onClick={() => setCurrentView('workbench')}
            className={`px-3 py-1 rounded-md text-xs transition-colors cursor-pointer flex items-center gap-1.5 ${
              currentView === 'workbench'
                ? 'bg-zinc-800 text-zinc-100 font-medium border border-zinc-700/60 shadow-sm'
                : 'text-zinc-400 hover:text-zinc-200'
            }`}
          >
            <Box className="h-3.5 w-3.5 text-zinc-400" />
            <span>3D Workbench</span>
          </button>
        </div>

        {/* Impact Telemetry Tags */}
        <div className="flex flex-wrap items-center gap-2 text-xs">
          {/* Self-Healing Dynamic Retry Tag */}
          {isRunning && selfHealingRetries > 0 && (
            <div className="px-2.5 py-1 rounded-md bg-amber-950/40 border border-amber-800/60 text-amber-300 font-mono text-[11px] flex items-center gap-1.5">
              <RefreshCw className="h-3 w-3 animate-spin text-amber-400" />
              <span>Retry {selfHealingRetries}/4 (Gate Fix In-Flight)</span>
            </div>
          )}
          {!isRunning &&
            ((activeRunResult?.self_healing_applied && (activeRunResult?.repairs_applied?.length ?? 0) > 0) ||
              selfHealingRetries > 1) && (
              <div className="px-2.5 py-1 rounded-md bg-zinc-900 border border-zinc-800 text-emerald-400 font-mono text-[11px] flex items-center gap-1.5">
                <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
                <span>Patched on Retry {activeRunResult?.repair_attempts || selfHealingRetries}/4</span>
              </div>
            )}

          {/* Latency */}
          <div className="px-2.5 py-1 rounded-md bg-zinc-900/90 border border-zinc-800 flex items-center gap-1.5">
            <Clock className="h-3.5 w-3.5 text-zinc-400" />
            <span className="text-zinc-400">Synthesis:</span>
            <span className="font-mono text-zinc-200 tabular-nums">
              {totalTime > 0 ? `${totalTime}s` : '—'}
            </span>
          </div>

          {/* Cost */}
          <div className="px-2.5 py-1 rounded-md bg-zinc-900/90 border border-zinc-800 flex items-center gap-1.5">
            <DollarSign className="h-3.5 w-3.5 text-zinc-400" />
            <span className="text-zinc-400">Compute:</span>
            <span className="font-mono text-zinc-200 tabular-nums">
              {activeCost ? `$${activeCost.total_cost_usd.toFixed(4)}` : '—'}
            </span>
          </div>

          {/* Mask IoU */}
          <div
            className={`px-2.5 py-1 rounded-md flex items-center gap-1.5 ${
              currentIoU === null || currentIoU >= 60
                ? 'bg-zinc-900/90 border border-zinc-800'
                : 'bg-rose-950/40 border border-rose-800/60'
            }`}
          >
            {currentIoU !== null && currentIoU < 60 ? (
              <AlertTriangle className="h-3.5 w-3.5 text-rose-400" />
            ) : (
              <ShieldCheck className={`h-3.5 w-3.5 ${currentIoU !== null ? 'text-emerald-400' : 'text-zinc-500'}`} />
            )}
            <span className="text-zinc-400">Mask IoU:</span>
            <span
              className={`font-mono tabular-nums ${
                currentIoU === null
                  ? 'text-zinc-400'
                  : currentIoU >= 60
                    ? 'text-emerald-400 font-medium'
                    : 'text-rose-400 font-medium'
              }`}
            >
              {currentIoU !== null ? `${currentIoU}%` : '—'}
            </span>
          </div>
        </div>
      </header>

      {/* ──────────────────────────────────────────────────────────── */}
      {/* 3D Workbench View or Pipeline Studio View                     */}
      {/* ──────────────────────────────────────────────────────────── */}
      {currentView === 'workbench' ? (
        <div className="flex-1 flex flex-col min-h-0 overflow-hidden">
          <SceneCanvas
            scene={activeSceneGraph}
            simState={simState}
            rewardHistory={rewardHistory}
            isPlaying={isSimPlaying}
            onTogglePlay={handleToggleSimPlay}
            onResetSim={handleResetSim}
            onStepOracleEnd={handleStepOracleEnd}
            onManualAction={handleManualAction}
            sceneControls={
              <div className="flex items-center gap-2">
                <span className="text-zinc-400">Scene</span>
                <select
                  value={selectedSceneId}
                  onChange={(e) => setSelectedSceneId(e.target.value)}
                  className="bg-zinc-900 border border-zinc-700/80 rounded-lg px-2.5 py-1 text-xs text-zinc-100 focus:outline-none focus:border-zinc-500 cursor-pointer"
                >
                  {scenes.map((s) => (
                    <option key={s.file_id || s.scene_id} value={s.file_id || s.scene_id}>
                      {s.file_id === 'scene1_pick_place'
                        ? 'Scene 1: Red Cube Pick & Place'
                        : s.file_id === 'scene2_push_obstacle'
                          ? 'Scene 2: Push Around Obstacle'
                          : s.file_id === 'scene3_articulated_drawer'
                            ? 'Scene 3: Articulated Slide Drawer'
                            : s.scene_id}
                    </option>
                  ))}
                </select>
              </div>
            }
          />
        </div>
      ) : (
        <>
          {/* ──────────────────────────────────────────────────────────── */}
          {/* Interactive 8-Stage Pipeline Flow Header                      */}
          {/* ──────────────────────────────────────────────────────────── */}
          <section className="bg-zinc-900/60 border-b border-zinc-800/80 px-6 pt-5 pb-5 min-h-fit overflow-visible">
            <div className="flex items-center justify-between mb-3.5">
              <div className="flex items-center gap-2 text-xs font-medium text-zinc-300">
                <Activity className="h-3.5 w-3.5 text-zinc-400" />
                <span>End-to-End Autonomous Pipeline (MuJoCo 3.17 Physics)</span>
              </div>
              {isRunning && selfHealingRetries > 0 && (
                <div className="flex items-center gap-1.5 px-2.5 py-0.5 rounded bg-amber-950/40 border border-amber-800/60 text-amber-300 text-[11px] font-mono">
                  <RefreshCw className="h-3 w-3 animate-spin text-amber-400" />
                  Self-healing retry {selfHealingRetries}/4 in flight...
                </div>
              )}
              {!isRunning &&
                ((activeRunResult?.self_healing_applied && (activeRunResult?.repairs_applied?.length ?? 0) > 0) ||
                  selfHealingRetries > 1) && (
                  <div className="flex items-center gap-1.5 px-2.5 py-0.5 rounded bg-zinc-900 border border-zinc-800 text-emerald-400 text-[11px] font-mono">
                    <CheckCircle2 className="h-3 w-3 text-emerald-400" />
                    Self-healing patched on retry {activeRunResult?.repair_attempts || selfHealingRetries}/4
                  </div>
                )}
            </div>

            <div className="grid grid-cols-2 md:grid-cols-4 lg:grid-cols-8 gap-2.5 pt-1 pb-1 min-h-fit overflow-visible">
              {STAGES.map((st) => {
                const isCompleted = completedStages.includes(st.id);
                const isCurrent = activeStage === st.id;
                const timing = stageTimings[String(st.id)];

                let borderStyle = 'border-zinc-800/80 bg-zinc-900/30 text-zinc-400';
                if (isCurrent) {
                  borderStyle = 'border-emerald-500/80 bg-zinc-900 text-zinc-100 ring-1 ring-emerald-500/20';
                } else if (isCompleted) {
                  borderStyle = 'border-zinc-700/80 bg-zinc-900/60 text-zinc-200';
                }

                return (
                  <div
                    key={st.id}
                    className={`p-3 rounded-lg border transition-colors duration-150 relative flex flex-col justify-between min-h-[110px] overflow-visible ${borderStyle}`}
                  >
                    <div className="flex items-center justify-between gap-1 mb-1.5">
                      <span className="text-[9.5px] font-mono px-1.5 py-0.5 rounded bg-zinc-800/80 text-zinc-400 border border-zinc-700/40">
                        #{String(st.id).padStart(2, '0')}
                      </span>
                      {isCompleted ? (
                        <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400 shrink-0" />
                      ) : isCurrent ? (
                        <RefreshCw className="h-3.5 w-3.5 animate-spin text-emerald-400 shrink-0" />
                      ) : (
                        <span className="h-1.5 w-1.5 rounded-full bg-zinc-700 shrink-0" />
                      )}
                    </div>
                    <div className="font-medium text-xs text-zinc-100 truncate">{st.name}</div>
                    <div className="text-[10px] text-zinc-400 truncate mt-0.5">{st.desc}</div>
                    <div className="mt-2 text-[10px] font-mono text-zinc-500 flex items-center justify-between border-t border-zinc-800/60 pt-1.5">
                      <span>Status:</span>
                      <span
                        className={
                          isCompleted
                            ? 'text-emerald-400 font-medium'
                            : isCurrent
                              ? 'text-amber-400 font-medium'
                              : 'text-zinc-500'
                        }
                      >
                        {isCompleted ? (timing !== undefined ? `${timing}s` : 'done') : isCurrent ? 'running' : 'idle'}
                      </span>
                    </div>
                  </div>
                );
              })}
            </div>
          </section>

          {/* ──────────────────────────────────────────────────────────── */}
          {/* Control Bar                                                   */}
          {/* ──────────────────────────────────────────────────────────── */}
          <div className="border-b border-zinc-800 px-6 py-3 bg-zinc-900/30 flex flex-wrap items-center justify-between gap-4">
            <div className="flex flex-wrap items-center gap-3 text-xs">
              {/* Scene Preset Selector */}
              <div className="flex items-center gap-2">
                <span className="text-zinc-400 font-normal">Scene:</span>
                <select
                  value={selectedSceneId}
                  onChange={(e) => setSelectedSceneId(e.target.value)}
                  disabled={isRunning}
                  className="bg-zinc-900 border border-zinc-700/80 rounded-lg px-2.5 py-1.5 text-xs text-zinc-200 focus:outline-none focus:border-zinc-500 cursor-pointer"
                >
                  {scenes.map((s) => (
                    <option key={s.file_id || s.scene_id} value={s.file_id || s.scene_id}>
                      {s.file_id === 'scene1_pick_place'
                        ? 'Scene 1: Red Cube Pick & Place'
                        : s.file_id === 'scene2_push_obstacle'
                          ? 'Scene 2: Push Around Obstacle'
                          : s.file_id === 'scene3_articulated_drawer'
                            ? 'Scene 3: Articulated Slide Drawer'
                            : s.scene_id}
                    </option>
                  ))}
                </select>
              </div>

              {/* Model Provider Selector */}
              <div className="flex items-center gap-2">
                <span className="text-zinc-400 font-normal">Engine:</span>
                <select
                  value={provider}
                  onChange={(e) => setProvider(e.target.value)}
                  disabled={isRunning}
                  className="bg-zinc-900 border border-zinc-700/80 rounded-lg px-2.5 py-1.5 text-xs text-zinc-200 font-mono focus:outline-none focus:border-zinc-500 cursor-pointer"
                >
                  <option value="auto">Baseten: muse-spark-open-1026 (Live)</option>
                  <option value="meta">Meta API: muse-spark-1.2</option>
                  <option value="local">Deterministic Local (Offline)</option>
                </select>
              </div>

              {/* Fault Injection Toggle */}
              <label className="flex items-center gap-2 px-2.5 py-1.5 rounded-lg bg-zinc-900 border border-zinc-800 hover:border-zinc-700 cursor-pointer select-none">
                <input
                  type="checkbox"
                  checked={injectFault}
                  onChange={(e) => setInjectFault(e.target.checked)}
                  disabled={isRunning}
                  className="accent-amber-500 rounded"
                />
                <span className="text-zinc-300 font-normal">Inject Gate 3 Fault (Demo Self-Healing)</span>
              </label>

              {/* Video Upload Section for Stage 1 SAM 3.1 Perception */}
              <div className="flex items-center gap-2">
                <input
                  ref={videoInputRef}
                  type="file"
                  accept="video/mp4,video/webm,video/quicktime"
                  onChange={handleVideoFileChange}
                  disabled={isRunning || isUploadingVideo}
                  className="hidden"
                />
                {!uploadedVideoName ? (
                  <button
                    type="button"
                    onClick={() => videoInputRef.current?.click()}
                    disabled={isRunning || isUploadingVideo}
                    className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-zinc-900 border border-zinc-700/80 hover:border-zinc-500 text-zinc-200 hover:text-white transition-colors cursor-pointer"
                    title="Upload a tabletop MP4 video for Stage 1 SAM 3.1 mask tracking"
                  >
                    {isUploadingVideo ? (
                      <RefreshCw className="h-3.5 w-3.5 animate-spin text-zinc-400" />
                    ) : (
                      <Upload className="h-3.5 w-3.5 text-zinc-400" />
                    )}
                    <span className="font-normal">
                      {isUploadingVideo ? 'Uploading...' : 'Upload Video (.mp4)'}
                    </span>
                  </button>
                ) : (
                  <div className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-zinc-900 border border-zinc-700 text-zinc-200 font-mono text-[11px]">
                    <Video className="h-3.5 w-3.5 text-emerald-400 shrink-0" />
                    <span className="max-w-[160px] truncate" title={uploadedVideoName}>
                      {uploadedVideoName}
                    </span>
                    <button
                      type="button"
                      onClick={handleClearUploadedVideo}
                      disabled={isRunning}
                      className="ml-1 text-zinc-400 hover:text-white cursor-pointer"
                      title="Remove uploaded video"
                    >
                      <X className="h-3.5 w-3.5" />
                    </button>
                  </div>
                )}

                {/* User Intent Prompt Input Box */}
                <div className="flex items-center gap-1.5">
                  <input
                    type="text"
                    value={userPrompt}
                    onChange={(e) => setUserPrompt(e.target.value)}
                    disabled={isRunning}
                    placeholder="Task intent (e.g. Stack objects by stability)..."
                    className="w-64 sm:w-72 bg-zinc-900 border border-zinc-700/80 rounded-lg px-2.5 py-1.5 text-xs text-zinc-100 placeholder:text-zinc-500 focus:outline-none focus:border-zinc-500"
                  />
                </div>

                {/* Gymnasium Package (.zip) Export Button */}
                <a
                  href={`${API_BASE}/api/export/${encodeURIComponent(selectedSceneId)}`}
                  download={`worldforge_${selectedSceneId}_gym_pkg.zip`}
                  className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-zinc-900 border border-zinc-700/80 hover:border-zinc-500 text-zinc-200 hover:text-white transition-colors cursor-pointer"
                  title="Download standalone MuJoCo 3.17 + Gymnasium package (.zip)"
                >
                  <Download className="h-3.5 w-3.5 text-zinc-400" />
                  <span className="font-normal">Export Gym (.zip)</span>
                </a>
              </div>
            </div>

            {/* Action Button */}
            <button
              onClick={handleRunPipeline}
              disabled={isRunning}
              className={`px-4 py-2 rounded-lg font-medium text-xs flex items-center gap-2 transition-colors cursor-pointer ${
                isRunning
                  ? 'bg-zinc-800 text-zinc-500 cursor-not-allowed border border-zinc-700'
                  : 'bg-zinc-100 hover:bg-white text-zinc-950 font-semibold shadow-sm'
              }`}
            >
              {isRunning ? (
                <>
                  <RefreshCw className="h-3.5 w-3.5 animate-spin" />
                  Forging & Validating ({elapsedSeconds}s)...
                </>
              ) : (
                <>
                  <Play className="h-3.5 w-3.5 fill-zinc-950" />
                  Forge & Validate Environment
                </>
              )}
            </button>
          </div>

          {errorMsg && (
            <div className="bg-red-950/60 border-b border-red-800/80 px-6 py-2.5 text-xs text-red-200 flex items-center gap-2">
              <AlertTriangle className="h-4 w-4 text-red-400 shrink-0" />
              <span>{errorMsg}</span>
            </div>
          )}

          {/* ──────────────────────────────────────────────────────────── */}
          {/* 3-Pane Studio Workspace                                       */}
          {/* ──────────────────────────────────────────────────────────── */}
          <main className="flex-1 grid grid-cols-1 lg:grid-cols-12 divide-y lg:divide-y-0 lg:divide-x divide-zinc-800">
            {/* ── Left Pane: Perception & Render + Diff (4 Cols) ─────── */}
            <section className="lg:col-span-4 p-5 space-y-5 overflow-y-auto bg-zinc-950/50">
              <div>
                <div className="flex items-center justify-between mb-2">
                  <div className="flex items-center gap-2 flex-wrap">
                    <h2 className="text-xs font-medium text-zinc-300 flex items-center gap-1.5">
                      <Eye className="h-3.5 w-3.5 text-zinc-400" />
                      Stage 1: SAM 3.1
                    </h2>
                    <span
                      title="Active SAM 3.1 Inference Engine"
                      className="text-[9px] px-2 py-0.5 rounded font-mono font-medium border bg-zinc-900 border-zinc-800 text-zinc-300"
                    >
                      {activeRunResult?.sam_provider_used ||
                        liveSamProvider ||
                        status?.sam31?.provider ||
                        'sim-depth-seg (offline)'}
                    </span>
                  </div>
                  <span className="text-[10px] font-mono text-zinc-400">
                    {uploadedVideoName ? `Video: ${uploadedVideoName}` : '4px Boundary Erosion'}
                  </span>
                </div>
                <div key={`masks-box-${selectedSceneId}`} className="aspect-video w-full rounded-xl bg-zinc-900 border border-zinc-800 overflow-hidden relative group">
                  <img
                    key={`masks-img-${selectedSceneId}-${previewTimestamp}`}
                    src={
                      activeRenderDiff?.masks_url
                        ? `${API_BASE}${activeRenderDiff.masks_url}?scene=${encodeURIComponent(selectedSceneId)}&t=${previewTimestamp}`
                        : `${API_BASE}/outputs/${encodeURIComponent(selectedSceneId)}/frame0_masks.png?scene=${encodeURIComponent(selectedSceneId)}&t=${previewTimestamp}`
                    }
                    alt="SAM 3.1 Segmentation"
                    className="w-full h-full object-cover"
                    onError={(e) => {
                      (e.target as HTMLImageElement).src =
                        'data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" width="640" height="480" viewBox="0 0 640 480"><rect width="640" height="480" fill="%2318181b"/><text x="50%" y="50%" font-size="14" fill="%2371717a" text-anchor="middle" dominant-baseline="middle">Run synthesis to generate SAM 3.1 segmentation</text></svg>';
                    }}
                  />
                  <div className="absolute bottom-2 left-2 px-2 py-0.5 rounded bg-black/70 backdrop-blur text-[10px] font-mono text-zinc-300">
                    Frame 0 Mask Overlay
                  </div>
                </div>
              </div>

              <div>
                <div className="flex items-center justify-between mb-2">
                  <h2 className="text-xs font-medium text-zinc-300 flex items-center gap-1.5">
                    <Layers className="h-3.5 w-3.5 text-zinc-400" />
                    Stage 8: Render + Diff Mask IoU
                  </h2>
                  <span
                    className={`text-[10px] font-mono font-medium ${
                      currentIoU === null
                        ? 'text-zinc-400'
                        : currentIoU >= 60
                          ? 'text-emerald-400'
                          : 'text-rose-400'
                    }`}
                  >
                    {currentIoU !== null ? `${currentIoU}% IoU` : 'Awaiting run'}
                  </span>
                </div>
                <div key={`diff-box-${selectedSceneId}`} className="aspect-video w-full rounded-xl bg-zinc-900 border border-zinc-800 overflow-hidden relative">
                  <img
                    key={`diff-img-${selectedSceneId}-${previewTimestamp}`}
                    src={
                      activeRenderDiff?.overlay_url
                        ? `${API_BASE}${activeRenderDiff.overlay_url}?scene=${encodeURIComponent(selectedSceneId)}&t=${previewTimestamp}`
                        : `${API_BASE}/outputs/${encodeURIComponent(selectedSceneId)}/diff_overlay.png?scene=${encodeURIComponent(selectedSceneId)}&t=${previewTimestamp}`
                    }
                    alt="Render Diff Overlay"
                    className="w-full h-full object-cover"
                    onError={(e) => {
                      (e.target as HTMLImageElement).src =
                        'data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" width="640" height="480" viewBox="0 0 640 480"><rect width="640" height="480" fill="%2318181b"/><text x="50%" y="50%" font-size="14" fill="%2371717a" text-anchor="middle" dominant-baseline="middle">Render diff overlay</text></svg>';
                    }}
                  />
                  <div className="absolute bottom-2 left-2 px-2 py-0.5 rounded bg-black/70 backdrop-blur text-[10px] font-mono text-zinc-300 flex items-center gap-2">
                    <span className="h-2 w-2 rounded-full bg-emerald-500 inline-block" /> Overlap
                    <span className="h-2 w-2 rounded-full bg-rose-500 inline-block ml-1" /> Mismatch
                  </div>
                </div>
                {activeRenderDiff?.per_object_iou && Object.keys(activeRenderDiff.per_object_iou).length > 0 && (
                  <div className="mt-2 flex flex-wrap gap-1.5">
                    {Object.entries(activeRenderDiff.per_object_iou).map(([oid, val]) => (
                      <span
                        key={oid}
                        className="px-2 py-0.5 rounded bg-zinc-900 border border-zinc-800 text-[10px] font-mono text-zinc-300"
                      >
                        {oid}: <span className={val >= 0.6 ? 'text-emerald-400' : 'text-rose-400'}>{(val * 100).toFixed(1)}%</span>
                      </span>
                    ))}
                    {activeRenderDiff.refined && (
                      <span className="px-2 py-0.5 rounded bg-zinc-900 border border-zinc-800 text-[10px] font-mono text-zinc-400">
                        Refined ({activeRenderDiff.iterations_used ?? 0} iters)
                      </span>
                    )}
                  </div>
                )}
              </div>

              {/* 3D Lifting Telemetry */}
              <div className="p-3.5 rounded-xl bg-zinc-900/60 border border-zinc-800 text-xs space-y-2">
                <span className="font-medium text-zinc-300 flex items-center gap-1.5">
                  <Cpu className="h-3.5 w-3.5 text-zinc-400" />
                  Stage 2: 3D Lift Metric Invariants
                </span>
                <div className="grid grid-cols-2 gap-2 text-[11px] font-mono text-zinc-400">
                  <div>
                    Table Height:{' '}
                    <span className="text-zinc-200">
                      z = {(liveLiftInfo?.table_z ?? activeSceneGraph.table_z).toFixed(3)}m
                    </span>
                  </div>
                  <div>
                    Grounding: <span className="text-emerald-400">z + h/2 + 0.001m</span>
                  </div>
                  <div>
                    Lift Mode:{' '}
                    <span className="text-zinc-200">
                      {liveLiftInfo?.lift_mode || (uploadedVideoName ? 'depth / solvePnP' : 'depth_ransac')}
                    </span>
                  </div>
                  <div>
                    Objects: <span className="text-zinc-200">{activeSceneGraph.objects.length}</span>
                  </div>
                </div>
              </div>
            </section>

            {/* ── Center Pane: Tabbed Inspector & Live Reasoning (4 Cols) ─ */}
            <section className="lg:col-span-4 p-5 flex flex-col bg-zinc-950">
              <div className="flex items-center justify-between border-b border-zinc-800 pb-2 mb-3">
                <div className="flex items-center gap-1 bg-zinc-900 p-0.5 rounded-lg border border-zinc-800">
                  <button
                    onClick={() => setActiveTab('reasoning')}
                    className={`px-2.5 py-1 text-xs rounded-md font-medium transition-colors cursor-pointer ${
                      activeTab === 'reasoning'
                        ? 'bg-zinc-800 text-zinc-100 shadow-sm border border-zinc-700/60'
                        : 'text-zinc-400 hover:text-zinc-200'
                    }`}
                  >
                    Reasoning
                  </button>
                  <button
                    onClick={() => setActiveTab('scenegraph')}
                    className={`px-2.5 py-1 text-xs rounded-md font-medium transition-colors cursor-pointer ${
                      activeTab === 'scenegraph'
                        ? 'bg-zinc-800 text-zinc-100 shadow-sm border border-zinc-700/60'
                        : 'text-zinc-400 hover:text-zinc-200'
                    }`}
                  >
                    Scene Graph
                  </button>
                  <button
                    onClick={() => setActiveTab('mjcf')}
                    className={`px-2.5 py-1 text-xs rounded-md font-medium transition-colors cursor-pointer ${
                      activeTab === 'mjcf'
                        ? 'bg-zinc-800 text-zinc-100 shadow-sm border border-zinc-700/60'
                        : 'text-zinc-400 hover:text-zinc-200'
                    }`}
                  >
                    MJCF XML
                  </button>
                  <button
                    onClick={() => setActiveTab('reward')}
                    className={`px-2.5 py-1 text-xs rounded-md font-medium transition-colors cursor-pointer relative ${
                      activeTab === 'reward'
                        ? 'bg-zinc-800 text-zinc-100 shadow-sm border border-zinc-700/60'
                        : 'text-zinc-400 hover:text-zinc-200'
                    }`}
                  >
                    Reward Code
                    {repairDiff && (
                      <span className="inline-block ml-1.5 h-1.5 w-1.5 rounded-full bg-amber-400" />
                    )}
                  </button>
                </div>

                <div className="flex items-center gap-2">
                  <button
                    onClick={() => {
                      const text =
                        activeTab === 'reasoning'
                          ? liveReasoning
                          : activeTab === 'scenegraph'
                            ? displayedSceneGraph
                              ? JSON.stringify(displayedSceneGraph, null, 2)
                              : ''
                            : activeTab === 'mjcf'
                              ? displayedMjcf
                              : repairDiff
                                ? `${repairDiff}\n\n${displayedReward}`
                                : displayedReward;
                      handleCopy(text);
                    }}
                    className="p-1 rounded text-zinc-400 hover:text-zinc-200 cursor-pointer transition-colors"
                    title="Copy to clipboard"
                  >
                    {copied ? <Check className="h-4 w-4 text-emerald-400" /> : <Copy className="h-4 w-4" />}
                  </button>
                </div>
              </div>

              <div className="flex-1 rounded-xl bg-zinc-900 border border-zinc-800 p-3 font-mono text-[11px] overflow-y-auto max-h-[560px] leading-relaxed">
                {activeTab === 'reasoning' && (
                  <div className="space-y-2">
                    <div className="flex items-center gap-1.5 text-zinc-300 text-xs font-medium mb-2">
                      <Terminal className="h-3.5 w-3.5 text-zinc-400" />
                      Reasoning Stream ({reasoningModelLabel}):
                    </div>
                    {liveReasoning ? (
                      <p className="whitespace-pre-wrap text-zinc-300">{liveReasoning}</p>
                    ) : (
                      <p className="text-zinc-500">
                        Reasoning stream idle. Run synthesis to stream reasoning tokens.
                      </p>
                    )}
                    <div ref={reasoningEndRef} />
                  </div>
                )}

                {activeTab === 'scenegraph' && (
                  <pre className="text-zinc-300 whitespace-pre-wrap">
                    {displayedSceneGraph
                      ? JSON.stringify(displayedSceneGraph, null, 2)
                      : '// Pydantic V2 SceneGraph will appear here after Stage 4'}
                  </pre>
                )}

                {activeTab === 'mjcf' && (
                  <pre className="text-zinc-300 whitespace-pre-wrap">
                    {displayedMjcf
                      ? displayedMjcf
                      : '<!-- MuJoCo 3.17 MJCF XML will compile here in Stage 5 -->'}
                  </pre>
                )}

                {activeTab === 'reward' && (
                  <div className="space-y-3">
                    {repairDiff && (
                      <div className="p-2.5 rounded-lg bg-zinc-950/80 border border-amber-500/30">
                        <div className="text-amber-300 text-xs font-medium flex items-center gap-1.5 mb-1.5">
                          {isRunning && activeStage === 7 ? (
                            <RefreshCw className="h-3.5 w-3.5 text-amber-400 animate-spin" />
                          ) : (
                            <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
                          )}
                          Self-Healing Patch Diff:
                        </div>
                        <pre className="text-emerald-400 whitespace-pre-wrap font-mono text-[10.5px]">
                          {repairDiff}
                        </pre>
                      </div>
                    )}
                    <pre className="text-zinc-300 whitespace-pre-wrap font-mono text-[11px]">
                      {displayedReward
                        ? displayedReward
                        : '# Dense multi-stage reward function synthesized in Stage 6'}
                    </pre>
                  </div>
                )}
              </div>
            </section>

            {/* ── Right Pane: Validation Gates 1–5 & RL Rollout (4 Cols) ─ */}
            <section className="lg:col-span-4 p-5 space-y-5 overflow-y-auto bg-zinc-950/50">
              <div>
                <div className="flex items-center justify-between mb-2">
                  <h2 className="text-xs font-medium text-zinc-300 flex items-center gap-1.5">
                    <Video className="h-3.5 w-3.5 text-zinc-400" />
                    Physics Rollout
                  </h2>
                  {/* Video View Mode Selector */}
                  <div className="flex items-center rounded-lg bg-zinc-900 border border-zinc-800 p-0.5 text-[10px] font-mono">
                    <button
                      onClick={() => setVideoMode('ppo')}
                      className={`px-2 py-0.5 rounded font-medium transition-colors cursor-pointer ${
                        videoMode === 'ppo'
                          ? 'bg-zinc-800 text-zinc-100 shadow-sm border border-zinc-700/60'
                          : 'text-zinc-400 hover:text-zinc-200'
                      }`}
                      title="4.0s PPO Policy Rollout"
                    >
                      PPO Policy
                    </button>
                    <button
                      onClick={() => setVideoMode('oracle')}
                      className={`px-2 py-0.5 rounded font-medium transition-colors cursor-pointer ${
                        videoMode === 'oracle'
                          ? 'bg-zinc-800 text-zinc-100 shadow-sm border border-zinc-700/60'
                          : 'text-zinc-400 hover:text-zinc-200'
                      }`}
                      title="4.0s Waypoint Oracle Baseline"
                    >
                      Oracle Baseline
                    </button>
                    <button
                      onClick={() => setVideoMode('raw')}
                      className={`px-2 py-0.5 rounded font-medium transition-colors cursor-pointer ${
                        videoMode === 'raw'
                          ? 'bg-zinc-800 text-zinc-100 shadow-sm border border-zinc-700/60'
                          : 'text-zinc-400 hover:text-zinc-200'
                      }`}
                      title="Perception Frame 0 Overlay"
                    >
                      Perception
                    </button>
                  </div>
                </div>

                <div key={`rollout-box-${selectedSceneId}`} className="aspect-video w-full rounded-xl bg-zinc-900 border border-zinc-800 overflow-hidden relative">
                  {videoMode === 'raw' ? (
                    <img
                      key={`raw-${selectedSceneId}-${previewTimestamp}`}
                      src={
                        activeRenderDiff?.masks_url
                          ? `${API_BASE}${activeRenderDiff.masks_url}?scene=${encodeURIComponent(selectedSceneId)}&t=${previewTimestamp}`
                          : `${API_BASE}/outputs/${encodeURIComponent(selectedSceneId)}/frame0_masks.png?scene=${encodeURIComponent(selectedSceneId)}&t=${previewTimestamp}`
                      }
                      alt="Perception Frame 0"
                      className="w-full h-full object-cover"
                    />
                  ) : (
                    <video
                      key={`${videoMode}-${selectedSceneId}-${previewTimestamp}`}
                      src={
                        videoMode === 'oracle'
                          ? activePpoResults?.oracle_video_url
                            ? `${API_BASE}${activePpoResults.oracle_video_url}?scene=${encodeURIComponent(selectedSceneId)}&t=${previewTimestamp}`
                            : `${API_BASE}/outputs/${encodeURIComponent(selectedSceneId)}/oracle_rollout.mp4?scene=${encodeURIComponent(selectedSceneId)}&t=${previewTimestamp}`
                          : activePpoResults?.video_url
                            ? `${API_BASE}${activePpoResults.video_url}?scene=${encodeURIComponent(selectedSceneId)}&t=${previewTimestamp}`
                            : `${API_BASE}/outputs/${encodeURIComponent(selectedSceneId)}/rollout.mp4?scene=${encodeURIComponent(selectedSceneId)}&t=${previewTimestamp}`
                      }
                      controls
                      autoPlay
                      loop
                      muted
                      playsInline
                      className="w-full h-full object-cover"
                    />
                  )}
                  <div className="absolute bottom-2 left-2 px-2 py-0.5 rounded bg-black/70 backdrop-blur text-[10px] font-mono text-zinc-300">
                    {videoMode === 'oracle'
                      ? 'Waypoint Oracle · Franka Panda IK'
                      : videoMode === 'raw'
                        ? 'Perception Mask · 4px erosion'
                        : 'Residual PPO Policy · Franka Panda IK'}
                  </div>
                </div>
              </div>

              {/* Validation Gates 1–5 Checklist */}
              <div className="space-y-1.5">
                <h3 className="text-xs font-medium text-zinc-300 mb-2">
                  5-Gate Validation Pipeline
                </h3>
                {[
                  { num: 1, name: 'Numerical Stability', desc: '500 Steps · Zero NaNs · |qacc| < 1e6' },
                  { num: 2, name: 'Static Equilibrium', desc: '250 Steps · Resting Drift < 2mm' },
                  { num: 3, name: 'Reward Variance', desc: 'σ > 1e-4 · Non-Degenerate Reward' },
                  { num: 4, name: 'Waypoint Oracle', desc: 'Closed-Loop Success Nominal' },
                  { num: 5, name: 'Oracle + Residual Smoke Test', desc: 'PPO Residual Beats Random Baseline' },
                ].map((g) => {
                  const gateInfo = liveGateResults[String(g.num)] ?? activeRunResult?.gate_results?.[String(g.num)];
                  const isPassed = gateInfo?.passed === true;
                  const isFailed = gateInfo?.passed === false;
                  const isSkipped = gateInfo?.skipped === true;

                  return (
                    <div
                      key={g.num}
                      className={`px-3 py-2 rounded-lg border transition-all text-xs flex items-center justify-between ${
                        isFailed
                          ? 'bg-rose-950/30 border-rose-800/60 text-rose-200'
                          : isPassed
                            ? 'bg-zinc-900/80 border-zinc-800/80'
                            : 'bg-zinc-900/40 border-zinc-800/60 text-zinc-400'
                      }`}
                    >
                      <div className="flex items-center gap-2 min-w-0">
                        {isFailed ? (
                          <AlertTriangle className="h-4 w-4 text-rose-400 shrink-0" />
                        ) : isPassed ? (
                          <CheckCircle2 className="h-4 w-4 text-emerald-500/80 shrink-0" />
                        ) : (
                          <span className="h-2 w-2 mx-1 rounded-full bg-zinc-600 shrink-0" />
                        )}
                        <div className="min-w-0">
                          <span className={`font-medium ${isFailed ? 'text-rose-300' : isPassed ? 'text-zinc-200' : 'text-zinc-300'}`}>
                            Gate {g.num}: {g.name}
                          </span>
                          <p className="text-[10px] text-zinc-400 font-mono truncate">
                            {formatGateMetrics(g.num, gateInfo, g.desc)}
                          </p>
                        </div>
                      </div>
                      <span
                        className={`font-mono text-[9px] px-1.5 py-0.5 rounded border font-medium shrink-0 ml-2 ${
                          isFailed
                            ? 'bg-rose-950/80 text-rose-300 border-rose-800'
                            : isPassed
                              ? 'bg-zinc-900 text-emerald-400 border-zinc-800'
                              : 'bg-zinc-900 text-zinc-500 border-zinc-800'
                        }`}
                      >
                        {isFailed ? 'FAILED' : isPassed ? 'NOMINAL' : isSkipped ? 'SKIPPED' : 'PENDING'}
                      </span>
                    </div>
                  );
                })}
              </div>

              {/* Interactive Recharts Learning Curve */}
              <div className="p-3.5 rounded-xl bg-zinc-900 border border-zinc-800">
                <div className="flex items-center justify-between text-xs mb-2">
                  <span className="font-medium text-zinc-300">PPO Convergence (Timesteps vs Return)</span>
                  <span className="text-[10px] font-mono text-zinc-300">
                    Mean Return:{' '}
                    <span className={activePpoResults ? 'text-emerald-400' : 'text-zinc-500'}>
                      {activePpoResults
                        ? `${activePpoResults.eval_mean_return >= 0 ? '+' : ''}${activePpoResults.eval_mean_return.toFixed(1)}`
                        : '—'}
                    </span>
                  </span>
                </div>
                <div className="h-32 w-full">
                  {activePpoResults?.learning_curve?.length ? (
                    <ResponsiveContainer width="100%" height="100%">
                      <AreaChart
                        data={activePpoResults.learning_curve}
                        margin={{ top: 5, right: 10, left: -20, bottom: 0 }}
                      >
                        <CartesianGrid strokeDasharray="2 2" stroke="#27272a" />
                        <XAxis dataKey="timesteps" stroke="#71717a" fontSize={10} tickLine={false} />
                        <YAxis stroke="#71717a" fontSize={10} tickLine={false} />
                        <Tooltip
                          contentStyle={{
                            backgroundColor: '#18181b',
                            borderColor: '#27272a',
                            borderRadius: '6px',
                            fontSize: '11px',
                          }}
                          labelStyle={{ color: '#a1a1aa' }}
                        />
                        <Area
                          type="monotone"
                          dataKey="mean_reward"
                          stroke="#10b981"
                          strokeWidth={1.5}
                          fill="#10b981"
                          fillOpacity={0.06}
                        />
                      </AreaChart>
                    </ResponsiveContainer>
                  ) : (
                    <div className="h-full w-full rounded-lg border border-dashed border-zinc-800 flex items-center justify-center text-[11px] font-mono text-zinc-500">
                      {isRunning ? 'Training Residual PPO in Stage 7...' : 'Run synthesis to plot PPO learning curve'}
                    </div>
                  )}
                </div>
              </div>
            </section>
          </main>
        </>
      )}
    </div>
  );
}

export default App;
