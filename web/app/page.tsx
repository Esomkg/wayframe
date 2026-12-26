"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import dynamic from "next/dynamic";
import {
  Activity,
  AlertTriangle,
  Camera,
  Cpu,
  Crosshair,
  Layers,
  Pause,
  Play,
  RotateCcw,
  ShieldCheck,
  Trash2,
} from "lucide-react";
import {
  fetchEvals,
  fetchSceneDetail,
  fetchSceneFrame,
  fetchScenes,
  postCounterfactual,
} from "@/lib/api";
import type {
  CameraPreset,
  CounterfactualObstacle,
  EvalReports,
  FrameBundle,
  LidarColorMode,
  ObstacleKind,
  SceneDetail,
  SceneMetadata,
} from "@/lib/types";

const WayframeViewport3D = dynamic(() => import("@/components/WayframeViewport3D"), {
  ssr: false,
  loading: () => (
    <div className="flex h-full w-full items-center justify-center bg-carbon-950 font-mono text-xs text-stone">
      INITIALIZING 3D WEBGL PERCEPTION ENGINE...
    </div>
  ),
});

const OBSTACLE_PRESETS: { kind: ObstacleKind; label: string; desc: string }[] = [
  { kind: "jaywalker", label: "Jaywalker", desc: "Pedestrian stepping into lane (1.6 m/s)" },
  { kind: "stalled_vehicle", label: "Stalled Car", desc: "Stopped vehicle blocking corridor" },
  { kind: "cut_in", label: "Sudden Cut-In", desc: "Adjacent sedan merging sharply" },
  { kind: "construction_cone", label: "Barrier", desc: "Static work-zone cone / Jersey block" },
];

const MAX_OBSTACLES = 12;

export default function WayframeStudioPage() {
  const [scenes, setScenes] = useState<SceneMetadata[]>([]);
  const [selectedSceneId, setSelectedSceneId] = useState<string>("sf-market-intersection");
  const [sceneDetail, setSceneDetail] = useState<SceneDetail | null>(null);
  const [frameIdx, setFrameIdx] = useState<number>(10);
  const [frame, setFrame] = useState<FrameBundle | null>(null);
  const [evals, setEvals] = useState<EvalReports | null>(null);
  const [error, setError] = useState<string | null>(null);
  const requestSeqRef = useRef(0);
  const frameCacheRef = useRef<Map<string, FrameBundle>>(new Map());

  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [cameraPreset, setCameraPreset] = useState<CameraPreset>("chase");
  const [lidarColorMode, setLidarColorMode] = useState<LidarColorMode>("semantic");

  const [showLidar, setShowLidar] = useState(true);
  const [showBoxes, setShowBoxes] = useState(true);
  const [showLabels, setShowLabels] = useState(true);
  const [showForecasts, setShowForecasts] = useState(true);
  const [showUncertainty, setShowUncertainty] = useState(true);
  const [showMap, setShowMap] = useState(true);

  const [dropModeActive, setDropModeActive] = useState(false);
  const [selectedObstacleKind, setSelectedObstacleKind] = useState<ObstacleKind>("jaywalker");
  const [obstacles, setObstacles] = useState<CounterfactualObstacle[]>([]);
  const [isReplanning, setIsReplanning] = useState(false);

  // Initial load: scenes + CI eval gate reports
  useEffect(() => {
    Promise.all([fetchScenes(), fetchEvals()])
      .then(([scList, ev]) => {
        setScenes(scList);
        setEvals(ev);
        if (scList.length > 0) {
          setSelectedSceneId(scList[0].scene_id);
        }
      })
      .catch((err) => setError(String(err)));
  }, []);

  // Load HD map when scene changes
  useEffect(() => {
    if (!selectedSceneId) return;
    setObstacles([]);
    setFrameIdx(10);
    setIsPlaying(false);
    fetchSceneDetail(selectedSceneId)
      .then(setSceneDetail)
      .catch((err) => setError(String(err)));
  }, [selectedSceneId]);

  // Load frame + run counterfactual if obstacles exist (sequence-guarded against races)
  const loadFrame = useCallback(
    async (sid: string, fidx: number, activeObstacles: CounterfactualObstacle[]) => {
      const seq = ++requestSeqRef.current;
      const cacheKey = `${sid}:${fidx}`;
      try {
        let base = frameCacheRef.current.get(cacheKey);
        if (!base) {
          base = await fetchSceneFrame(sid, fidx);
          frameCacheRef.current.set(cacheKey, base);
        }
        if (seq !== requestSeqRef.current) return;
        if (activeObstacles.length > 0) {
          const cf = await postCounterfactual(sid, fidx, activeObstacles);
          if (seq !== requestSeqRef.current) return;
          setFrame({
            ...base,
            tracked_boxes: cf.tracked_boxes,
            forecasts: cf.forecasts,
            plan: cf.plan,
            baseline_plan: cf.baseline_plan,
            candidates: cf.candidates,
            inference_ms: cf.inference_ms,
          });
        } else {
          setFrame({ ...base, baseline_plan: null });
        }
        setError(null);
      } catch (err) {
        if (seq !== requestSeqRef.current) return;
        setError(String(err));
      }
    },
    []
  );

  useEffect(() => {
    if (!selectedSceneId) return;
    loadFrame(selectedSceneId, frameIdx, obstacles);
  }, [selectedSceneId, frameIdx, obstacles, loadFrame]);

  // 10 Hz playback loop
  useEffect(() => {
    if (!isPlaying || !sceneDetail) return;
    const id = setInterval(() => {
      setFrameIdx((prev) => (prev + 1) % sceneDetail.num_frames);
    }, 100);
    return () => clearInterval(id);
  }, [isPlaying, sceneDetail]);

  const handleDropObstacle = useCallback(
    async (x: number, y: number) => {
      setIsReplanning(true);
      const next: CounterfactualObstacle = {
        obstacle_id: `${selectedObstacleKind}-${Date.now().toString().slice(-4)}`,
        kind: selectedObstacleKind,
        x,
        y,
      };
      setObstacles((prev) => (prev.length >= MAX_OBSTACLES ? prev : [...prev, next]));
      setDropModeActive(false);
      setIsReplanning(false);
    },
    [selectedObstacleKind]
  );

  const injectQuickHazard = () => {
    handleDropObstacle(13.5, selectedObstacleKind === "jaywalker" ? -1.4 : 0.0);
  };

  const actionTone =
    frame?.plan.action === "emergency_brake"
      ? "border-coral bg-coral/15 text-coral"
      : frame?.plan.action === "cruise"
        ? "border-phosphor/60 bg-phosphor/10 text-phosphor"
        : "border-amber-500/60 bg-amber-500/10 text-amber-400";

  return (
    <div className="flex h-screen w-screen flex-col bg-carbon-950 font-sans text-bone">
      {/* Top Industrial Telemetry Header */}
      <header className="flex h-12 shrink-0 items-center justify-between border-b border-carbon-700 bg-carbon-900 px-4">
        <div className="flex items-center gap-4">
          <div className="flex items-center gap-2">
            <span className="inline-block h-2.5 w-2.5 rounded-full bg-amber-500" />
            <span className="font-mono text-sm font-semibold tracking-wider text-bone">
              WAYFRAME
            </span>
            <span className="hidden rounded border border-carbon-700 bg-carbon-850 px-1.5 py-0.5 font-mono text-[10px] text-stone md:inline">
              MTR-6M · ONNX
            </span>
          </div>

          <select
            value={selectedSceneId}
            onChange={(e) => setSelectedSceneId(e.target.value)}
            className="rounded border border-carbon-700 bg-carbon-850 px-2.5 py-1 font-mono text-xs text-bone outline-none focus:border-amber-500"
          >
            {scenes.map((s) => (
              <option key={s.scene_id} value={s.scene_id}>
                {s.name}
              </option>
            ))}
          </select>
        </div>

        {/* Camera Presets + CI Gate Telemetry */}
        <div className="flex items-center gap-3">
          <div className="hidden items-center gap-1 rounded border border-carbon-700 bg-carbon-850 p-0.5 lg:flex">
            {(["chase", "bev", "ego_roof"] as CameraPreset[]).map((cam) => (
              <button
                key={cam}
                onClick={() => setCameraPreset(cam)}
                className={`flex items-center gap-1 rounded px-2 py-0.5 font-mono text-[11px] uppercase transition ${
                  cameraPreset === cam
                    ? "bg-amber-500 text-carbon-950 font-semibold"
                    : "text-stone hover:text-bone"
                }`}
              >
                <Camera className="h-3 w-3" />
                {cam.replace("_", " ")}
              </button>
            ))}
          </div>

          {frame && (
            <div className="flex items-center gap-1.5 rounded border border-carbon-700 bg-carbon-850 px-2 py-1 font-mono text-[11px] text-stone">
              <Cpu className="h-3.5 w-3.5 text-amber-400" />
              <span>{frame.inference_ms.toFixed(1)} ms</span>
            </div>
          )}

          {evals?.eval_gate && (
            <div
              title={evals.eval_gate.failures.join("; ") || "All evaluation limits met"}
              className={`hidden items-center gap-1.5 rounded border px-2 py-1 font-mono text-[11px] xl:flex ${
                evals.eval_gate.passed
                  ? "border-phosphor/40 bg-phosphor/10 text-phosphor"
                  : "border-coral bg-coral/15 text-coral"
              }`}
            >
              <ShieldCheck className="h-3.5 w-3.5" />
              <span>
                minADE {evals.eval_gate.metrics.forecasting.minADE_6.toFixed(2)}m · MOTA{" "}
                {(evals.eval_gate.metrics.tracking.mota * 100).toFixed(1)}% ·{" "}
                {(evals.eval_gate.metrics.safety.collision_rate * 100).toFixed(0)}% COLL
              </span>
            </div>
          )}
        </div>
      </header>

      {/* Main Split: 3D WebGL Canvas + Right Telemetry Inspector */}
      <div className="relative flex min-h-0 flex-1">
        <main className="relative min-w-0 flex-1">
          {error && (
            <div className="absolute left-4 top-4 z-20 rounded border border-coral bg-carbon-900/95 px-3 py-2 font-mono text-xs text-coral">
              {error}
            </div>
          )}

          {dropModeActive && (
            <div className="pointer-events-none absolute left-1/2 top-4 z-20 -translate-x-1/2 rounded border border-coral bg-carbon-900/95 px-4 py-1.5 font-mono text-xs text-bone shadow-lg">
              CLICK ANYWHERE ON THE 3D ROAD TO INJECT{" "}
              <span className="font-bold text-coral">
                {selectedObstacleKind.replace("_", " ").toUpperCase()}
              </span>
            </div>
          )}

          {/* Top-left floating scene telemetry */}
          {frame && sceneDetail && (
            <div className="pointer-events-none absolute left-4 top-4 z-10 flex flex-col gap-1.5">
              <div className="rounded border border-carbon-700/80 bg-carbon-900/85 px-3 py-2 backdrop-blur-sm">
                <div className="font-mono text-[10px] uppercase tracking-widest text-stone">
                  {sceneDetail.city} · FRAME {String(frame.frame_idx).padStart(2, "0")}/
                  {sceneDetail.num_frames - 1} · T+{frame.timestamp_s.toFixed(1)}s
                </div>
                <div className="mt-1 flex items-baseline gap-4 font-mono">
                  <div>
                    <span className="text-xl font-bold text-bone">
                      {(Math.hypot(frame.ego_pose.vx, frame.ego_pose.vy) * 3.6).toFixed(0)}
                    </span>
                    <span className="ml-1 text-[11px] text-stone">km/h</span>
                  </div>
                  <div className="text-xs text-stone">
                    {frame.lidar_points.length.toLocaleString()} LiDAR pts ·{" "}
                    {frame.tracked_boxes.length} tracks
                  </div>
                </div>
              </div>
            </div>
          )}

          {frame && sceneDetail && (
            <WayframeViewport3D
              hdMap={sceneDetail.hd_map}
              egoPose={frame.ego_pose}
              lidarPoints={frame.lidar_points}
              trackedBoxes={frame.tracked_boxes}
              forecasts={frame.forecasts}
              plan={frame.plan}
              baselinePlan={frame.baseline_plan}
              cameraPreset={cameraPreset}
              lidarColorMode={lidarColorMode}
              showLidar={showLidar}
              showBoxes={showBoxes}
              showLabels={showLabels}
              showForecasts={showForecasts}
              showUncertainty={showUncertainty}
              showMap={showMap}
              dropModeActive={dropModeActive}
              onDropObstacle={handleDropObstacle}
            />
          )}
        </main>

        {/* Right Engineering Inspector Rail */}
        <aside className="flex w-80 shrink-0 flex-col gap-4 overflow-y-auto border-l border-carbon-700 bg-carbon-900 p-4">
          {/* Ego Planner Verdict */}
          {frame && (
            <section className="rounded border border-carbon-700 bg-carbon-850 p-3">
              <div className="flex items-center justify-between">
                <span className="flex items-center gap-1.5 font-mono text-[11px] uppercase tracking-wider text-stone">
                  <Activity className="h-3.5 w-3.5 text-amber-400" />
                  Frenet/MPC Planner
                </span>
                <span className={`rounded border px-2 py-0.5 font-mono text-[10px] font-bold uppercase ${actionTone}`}>
                  {frame.plan.action.replace("_", " ")}
                </span>
              </div>

              <div className="mt-3 grid grid-cols-2 gap-2 font-mono text-xs">
                <div className="rounded bg-carbon-900 p-2">
                  <div className="text-[10px] text-stone">MIN CLEARANCE</div>
                  <div className="mt-0.5 text-sm font-semibold text-bone">
                    {frame.plan.min_clearance_m.toFixed(2)} m
                  </div>
                </div>
                <div className="rounded bg-carbon-900 p-2">
                  <div className="text-[10px] text-stone">MIN TTC</div>
                  <div className="mt-0.5 text-sm font-semibold text-bone">
                    {frame.plan.min_ttc_s >= 9.9 ? ">10s" : `${frame.plan.min_ttc_s.toFixed(1)} s`}
                  </div>
                </div>
                <div className="rounded bg-carbon-900 p-2">
                  <div className="text-[10px] text-stone">TARGET SPEED</div>
                  <div className="mt-0.5 text-sm font-semibold text-bone">
                    {frame.plan.target_speed_mps.toFixed(1)} m/s
                  </div>
                </div>
                <div className="rounded bg-carbon-900 p-2">
                  <div className="text-[10px] text-stone">LATERAL SHIFT</div>
                  <div className="mt-0.5 text-sm font-semibold text-bone">
                    {frame.plan.lateral_offset_m >= 0 ? "+" : ""}
                    {frame.plan.lateral_offset_m.toFixed(1)} m
                  </div>
                </div>
              </div>

              {frame.baseline_plan && (
                <div className="mt-2.5 rounded border border-amber-500/40 bg-amber-500/10 p-2 font-mono text-[11px]">
                  <div className="text-[10px] uppercase text-amber-400">Counterfactual Delta</div>
                  <div className="mt-0.5 text-bone">
                    {frame.baseline_plan.action.toUpperCase()} →{" "}
                    <span className="font-bold text-amber-400">
                      {frame.plan.action.toUpperCase()}
                    </span>
                  </div>
                </div>
              )}
            </section>
          )}

          {/* Counterfactual Hazard Injector */}
          <section className="rounded border border-carbon-700 bg-carbon-850 p-3">
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-1.5 font-mono text-[11px] uppercase tracking-wider text-stone">
                <AlertTriangle className="h-3.5 w-3.5 text-coral" />
                Counterfactual What-If
              </span>
              {obstacles.length > 0 && (
                <button
                  onClick={() => setObstacles([])}
                  className="flex items-center gap-1 font-mono text-[10px] text-coral hover:underline"
                >
                  <Trash2 className="h-3 w-3" /> Clear ({obstacles.length}/{MAX_OBSTACLES})
                </button>
              )}
            </div>

            <div className="mt-2.5 grid grid-cols-2 gap-1.5">
              {OBSTACLE_PRESETS.map((p) => (
                <button
                  key={p.kind}
                  onClick={() => setSelectedObstacleKind(p.kind)}
                  className={`rounded border px-2 py-1.5 text-left font-mono text-[11px] transition ${
                    selectedObstacleKind === p.kind
                      ? "border-coral bg-coral/15 text-bone"
                      : "border-carbon-700 bg-carbon-900 text-stone hover:text-bone"
                  }`}
                >
                  {p.label}
                </button>
              ))}
            </div>

            <div className="mt-2.5 flex gap-2">
              <button
                onClick={() => setDropModeActive((v) => !v)}
                disabled={obstacles.length >= MAX_OBSTACLES}
                className={`flex flex-1 items-center justify-center gap-1.5 rounded border px-2.5 py-1.5 font-mono text-xs font-semibold transition disabled:opacity-40 ${
                  dropModeActive
                    ? "border-coral bg-coral text-carbon-950"
                    : "border-amber-500/70 bg-amber-500/15 text-amber-400 hover:bg-amber-500/25"
                }`}
              >
                <Crosshair className="h-3.5 w-3.5" />
                {obstacles.length >= MAX_OBSTACLES
                  ? "Max 12 Reached"
                  : dropModeActive
                    ? "Click 3D Road..."
                    : "Click-to-Drop"}
              </button>
              <button
                onClick={injectQuickHazard}
                disabled={isReplanning || obstacles.length >= MAX_OBSTACLES}
                className="rounded border border-carbon-700 bg-carbon-900 px-2.5 py-1.5 font-mono text-xs text-bone hover:border-amber-500 disabled:opacity-40"
              >
                Quick Drop
              </button>
            </div>
          </section>

          {/* Sensor & Perception Layers */}
          <section className="rounded border border-carbon-700 bg-carbon-850 p-3">
            <div className="flex items-center gap-1.5 font-mono text-[11px] uppercase tracking-wider text-stone">
              <Layers className="h-3.5 w-3.5 text-amber-400" />
              3D Perception Layers
            </div>

            <div className="mt-2.5">
              <div className="font-mono text-[10px] uppercase text-stone">LiDAR Shader</div>
              <div className="mt-1 grid grid-cols-3 gap-1">
                {(["semantic", "height", "intensity"] as LidarColorMode[]).map((mode) => (
                  <button
                    key={mode}
                    onClick={() => setLidarColorMode(mode)}
                    className={`rounded border py-1 font-mono text-[10px] uppercase ${
                      lidarColorMode === mode
                        ? "border-amber-500 bg-amber-500/20 text-amber-400"
                        : "border-carbon-700 bg-carbon-900 text-stone"
                    }`}
                  >
                    {mode}
                  </button>
                ))}
              </div>
            </div>

            <div className="mt-3 space-y-1.5 font-mono text-xs">
              {[
                ["LiDAR Point Cloud", showLidar, setShowLidar],
                ["3D Oriented Boxes", showBoxes, setShowBoxes],
                ["Track ID HUD Tags", showLabels, setShowLabels],
                ["6-Mode MTR Ribbons", showForecasts, setShowForecasts],
                ["Uncertainty Cones", showUncertainty, setShowUncertainty],
                ["HD Vector Lane Map", showMap, setShowMap],
              ].map(([label, val, setter]) => (
                <label
                  key={label as string}
                  className="flex cursor-pointer items-center justify-between rounded bg-carbon-900 px-2.5 py-1.5"
                >
                  <span className="text-bone">{label as string}</span>
                  <input
                    type="checkbox"
                    checked={val as boolean}
                    onChange={(e) => (setter as React.Dispatch<React.SetStateAction<boolean>>)(e.target.checked)}
                    className="accent-amber-500"
                  />
                </label>
              ))}
            </div>
          </section>
        </aside>
      </div>

      {/* Bottom 10 Hz Playback Scrubber */}
      <footer className="flex h-12 shrink-0 items-center gap-4 border-t border-carbon-700 bg-carbon-900 px-4">
        <button
          onClick={() => setIsPlaying((p) => !p)}
          className="flex h-8 w-8 items-center justify-center rounded border border-amber-500/70 bg-amber-500/15 text-amber-400 hover:bg-amber-500/25"
          aria-label={isPlaying ? "Pause" : "Play"}
        >
          {isPlaying ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />}
        </button>

        <button
          onClick={() => {
            setIsPlaying(false);
            setFrameIdx(0);
          }}
          className="flex h-8 w-8 items-center justify-center rounded border border-carbon-700 bg-carbon-850 text-stone hover:text-bone"
          aria-label="Reset timeline"
        >
          <RotateCcw className="h-3.5 w-3.5" />
        </button>

        <input
          type="range"
          min={0}
          max={(sceneDetail?.num_frames || 40) - 1}
          value={frameIdx}
          onChange={(e) => {
            setIsPlaying(false);
            setFrameIdx(Number(e.target.value));
          }}
          className="h-1.5 flex-1 cursor-pointer accent-amber-500"
        />

        <span className="w-28 text-right font-mono text-xs text-stone">
          F{String(frameIdx).padStart(2, "0")} · {((frameIdx * (sceneDetail?.dt_s || 0.1))).toFixed(1)}s
        </span>
      </footer>
    </div>
  );
}
