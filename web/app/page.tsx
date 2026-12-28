"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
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
  fetchPlayback,
  fetchSceneDetail,
  fetchScenes,
  simulateObstacles,
} from "@/lib/api";
import { buildTimeline, egoAt, unpackLidar } from "@/lib/timeline";
import type { Sweep } from "@/lib/timeline";
import type {
  CameraPreset,
  EvalReports,
  LidarColorMode,
  ObstacleKind,
  PlacedObstacle,
  Playback,
  SceneDetail,
  SceneMetadata,
  Simulation,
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
// Dropping something this close to the end leaves no time to see what the car does, so start again
const REACTION_FRAMES = 60;
const REPLAY_LEAD_FRAMES = 5;

interface LoadedScene {
  detail: SceneDetail;
  playback: Playback;
  sweeps: Sweep[];
}

function describeOutcome(sim: Simulation): { title: string; detail: string; tone: string } {
  const gap = `${sim.closest_m.toFixed(1)} m`;
  const good = "border-phosphor/60 bg-phosphor/10 text-phosphor";
  switch (sim.outcome) {
    case "hit": {
      const speed = sim.frames.find((f) => f.frame_idx === sim.hit_frame)?.ego_pose.vx ?? 0;
      return {
        title: "Hit the obstacle",
        detail: `It could not avoid it, and was still doing ${(speed * 3.6).toFixed(0)} km/h.`,
        tone: "border-coral bg-coral/15 text-coral",
      };
    }
    case "stopped":
      return { title: "Stopped", detail: `It is waiting. Closest it came: ${gap}.`, tone: good };
    case "steered":
      return { title: "Steered around", detail: `Closest it came: ${gap}.`, tone: good };
    case "slowed":
      return { title: "Slowed down", detail: `Closest it came: ${gap}.`, tone: good };
    default:
      return {
        title: "No change needed",
        detail: `It never got in the car's way. Closest it came: ${gap}.`,
        tone: "border-carbon-700 bg-carbon-900 text-bone",
      };
  }
}

export default function WayframeStudioPage() {
  const [scenes, setScenes] = useState<SceneMetadata[]>([]);
  const [selectedSceneId, setSelectedSceneId] = useState<string>("sf-market-intersection");
  const [loaded, setLoaded] = useState<LoadedScene | null>(null);
  const [frameIdx, setFrameIdx] = useState<number>(0);
  const [evals, setEvals] = useState<EvalReports | null>(null);
  const [error, setError] = useState<string | null>(null);
  const sceneCacheRef = useRef<Map<string, LoadedScene>>(new Map());
  // The exact playback position in frames. The 3D view reads it on every screen frame; `frameIdx` is
  // the whole-number part, for everything that only needs to change ten times a second.
  const clock = useRef(0);
  const sliderRef = useRef<HTMLInputElement>(null);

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
  const [obstacles, setObstacles] = useState<PlacedObstacle[]>([]);
  const [simulation, setSimulation] = useState<Simulation | null>(null);
  const isSimulating = obstacles.length > 0 && simulation === null;

  const sceneDetail = loaded?.detail ?? null;
  const timeline = useMemo(
    () => (loaded ? buildTimeline(loaded.playback, simulation) : null),
    [loaded, simulation]
  );
  const frame = timeline?.frames[frameIdx] ?? null;
  const lastFrame = (timeline?.frames.length ?? 1) - 1;
  const outcome = simulation && describeOutcome(simulation);

  const seek = useCallback((time: number) => {
    clock.current = time;
    setFrameIdx(Math.floor(time));
    if (sliderRef.current) sliderRef.current.value = String(time);
  }, []);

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

  // Load the whole scene up front, so playback never waits for the network
  useEffect(() => {
    let current = true;
    setObstacles([]);
    setSimulation(null);
    setIsPlaying(false);
    setDropModeActive(false);
    seek(0);
    const show = (scene: LoadedScene) => {
      if (!current) return;
      sceneCacheRef.current.set(selectedSceneId, scene);
      setLoaded(scene);
      setError(null);
    };
    const cached = sceneCacheRef.current.get(selectedSceneId);
    if (cached) {
      show(cached);
    } else {
      setLoaded(null);
      Promise.all([fetchSceneDetail(selectedSceneId), fetchPlayback(selectedSceneId)])
        .then(([detail, playback]) => show({ detail, playback, sweeps: unpackLidar(playback) }))
        .catch((err) => current && setError(String(err)));
    }
    return () => {
      current = false;
    };
  }, [selectedSceneId, seek]);

  // Drive the scene again whenever something is dropped on the road, then play what happened
  useEffect(() => {
    if (obstacles.length === 0) return;
    let current = true;
    simulateObstacles(selectedSceneId, obstacles)
      .then((sim) => {
        if (!current) return;
        setSimulation(sim);
        setIsPlaying(true);
        setError(null);
      })
      .catch((err) => {
        if (!current) return;
        setObstacles([]);
        setError(String(err));
      });
    return () => {
      current = false;
    };
  }, [selectedSceneId, obstacles]);

  // Playback: advance with the screen's own refresh rate
  useEffect(() => {
    if (!isPlaying || !sceneDetail) return;
    let last = performance.now();
    let id = requestAnimationFrame(function tick(now) {
      const seconds = Math.min(0.1, Math.max(0, now - last) / 1000);
      last = now;
      const next = clock.current + seconds / sceneDetail.dt_s;
      if (next < lastFrame) {
        seek(next);
      } else if (simulation) {
        seek(lastFrame);
        setIsPlaying(false);
        return;
      } else {
        seek(0);
      }
      id = requestAnimationFrame(tick);
    });
    return () => cancelAnimationFrame(id);
  }, [isPlaying, sceneDetail, simulation, lastFrame, seek]);

  const togglePlay = () => {
    if (!isPlaying && clock.current >= lastFrame) {
      seek(simulation ? Math.max(0, simulation.frames[0].frame_idx - REPLAY_LEAD_FRAMES) : 0);
    }
    setIsPlaying((p) => !p);
  };

  const dropObstacle = useCallback(
    (x: number, y: number) => {
      const next: PlacedObstacle = {
        obstacle_id: `${selectedObstacleKind}-${Date.now().toString().slice(-6)}`,
        kind: selectedObstacleKind,
        x: Number(x.toFixed(2)),
        y: Number(y.toFixed(2)),
        from_frame: Math.floor(clock.current),
      };
      setIsPlaying(false);
      setSimulation(null);
      setObstacles((prev) => (prev.length >= MAX_OBSTACLES ? prev : [...prev, next]));
      setDropModeActive(false);
    },
    [selectedObstacleKind]
  );

  const clearObstacles = () => {
    setObstacles([]);
    setSimulation(null);
  };

  const leaveTimeToReact = () => {
    if (clock.current > lastFrame - REACTION_FRAMES) seek(0);
  };

  const toggleDropMode = () => {
    if (!dropModeActive) {
      setIsPlaying(false);
      leaveTimeToReact();
    }
    setDropModeActive((v) => !v);
  };

  /** Drop the hazard ahead of the car, further away the faster it is going. */
  const injectQuickHazard = () => {
    if (!timeline) return;
    leaveTimeToReact();
    const ego = egoAt(timeline, clock.current);
    const [ahead, side] =
      selectedObstacleKind === "cut_in"
        ? [6 + 0.5 * ego.vx, 3.2]
        : [10 + 1.6 * ego.vx, selectedObstacleKind === "jaywalker" ? -3 : 0];
    dropObstacle(ego.x + ahead, ego.y + side);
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

          {evals?.onnx_parity && (
            <div
              title="Forecasting model, typical time per run"
              className="flex items-center gap-1.5 rounded border border-carbon-700 bg-carbon-850 px-2 py-1 font-mono text-[11px] text-stone"
            >
              <Cpu className="h-3.5 w-3.5 text-amber-400" />
              <span>{evals.onnx_parity.p50_latency_ms_batch4.toFixed(2)} ms</span>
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

          {!loaded && !error && (
            <div
              role="status"
              className="flex h-full w-full items-center justify-center bg-carbon-950 font-mono text-xs text-stone"
            >
              LOADING SCENE...
            </div>
          )}

          {(isSimulating || outcome) && !dropModeActive && (
            <div
              role="status"
              className={`pointer-events-none absolute left-1/2 top-4 z-20 -translate-x-1/2 rounded border px-4 py-1.5 font-mono text-xs shadow-lg ${
                outcome ? outcome.tone : "border-amber-500/60 text-amber-400"
              }`}
              style={{ backgroundColor: "rgba(16, 17, 19, 0.92)" }}
            >
              {outcome ? outcome.title : "Working out what the car does..."}
            </div>
          )}

          {/* Top-left floating scene telemetry */}
          {frame && loaded && sceneDetail && (
            <div className="pointer-events-none absolute left-4 top-4 z-10 flex flex-col gap-1.5">
              <div className="rounded border border-carbon-700/80 bg-carbon-900/85 px-3 py-2 backdrop-blur-sm">
                <div className="font-mono text-[10px] uppercase tracking-widest text-stone">
                  {sceneDetail.city} · FRAME {String(frameIdx).padStart(2, "0")}/
                  {lastFrame} · T+{(frameIdx * sceneDetail.dt_s).toFixed(1)}s
                </div>
                <div className="mt-1 flex items-baseline gap-4 font-mono">
                  <div>
                    <span className="text-xl font-bold text-bone">
                      {(Math.hypot(frame.ego.vx, frame.ego.vy) * 3.6).toFixed(0)}
                    </span>
                    <span className="ml-1 text-[11px] text-stone">km/h</span>
                  </div>
                  <div className="text-xs text-stone">
                    {(
                      (loaded.sweeps[frame.scanFrame].fixed.xyz.length +
                        loaded.sweeps[frameIdx].moving.xyz.length) /
                      3
                    ).toLocaleString()}{" "}
                    LiDAR pts · {frame.boxes.length} tracks
                  </div>
                </div>
              </div>
            </div>
          )}

          {timeline && loaded && (
            <WayframeViewport3D
              hdMap={loaded.detail.hd_map}
              timeline={timeline}
              sweeps={loaded.sweeps}
              clock={clock}
              frameIdx={frameIdx}
              cameraPreset={cameraPreset}
              lidarColorMode={lidarColorMode}
              showLidar={showLidar}
              showBoxes={showBoxes}
              showLabels={showLabels}
              showForecasts={showForecasts}
              showUncertainty={showUncertainty}
              showMap={showMap}
              dropModeActive={dropModeActive}
              onDropObstacle={dropObstacle}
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
                  onClick={clearObstacles}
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
                onClick={toggleDropMode}
                disabled={!loaded || obstacles.length >= MAX_OBSTACLES}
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
                disabled={!loaded || isSimulating || obstacles.length >= MAX_OBSTACLES}
                className="rounded border border-carbon-700 bg-carbon-900 px-2.5 py-1.5 font-mono text-xs text-bone hover:border-amber-500 disabled:opacity-40"
              >
                Quick Drop
              </button>
            </div>

            {outcome && (
              <div className={`mt-2.5 rounded border p-2 font-mono text-[11px] ${outcome.tone}`}>
                <div className="font-bold">{outcome.title}</div>
                <div className="mt-0.5 text-bone">{outcome.detail}</div>
              </div>
            )}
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

      {/* Bottom Playback Scrubber */}
      <footer className="flex h-12 shrink-0 items-center gap-4 border-t border-carbon-700 bg-carbon-900 px-4">
        <button
          onClick={togglePlay}
          className="flex h-8 w-8 items-center justify-center rounded border border-amber-500/70 bg-amber-500/15 text-amber-400 hover:bg-amber-500/25"
          aria-label={isPlaying ? "Pause" : "Play"}
        >
          {isPlaying ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />}
        </button>

        <button
          onClick={() => {
            setIsPlaying(false);
            seek(0);
          }}
          className="flex h-8 w-8 items-center justify-center rounded border border-carbon-700 bg-carbon-850 text-stone hover:text-bone"
          aria-label="Reset timeline"
        >
          <RotateCcw className="h-3.5 w-3.5" />
        </button>

        <input
          ref={sliderRef}
          type="range"
          aria-label="Timeline"
          min={0}
          max={lastFrame}
          step={0.01}
          defaultValue={0}
          onChange={(e) => {
            setIsPlaying(false);
            seek(Number(e.target.value));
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
