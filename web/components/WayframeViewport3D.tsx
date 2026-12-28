"use client";

import React, { memo, useEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import { Canvas, ThreeEvent, useFrame, useThree } from "@react-three/fiber";
import { Grid, Html, Line, OrbitControls } from "@react-three/drei";
import type { OrbitControls as OrbitControlsImpl } from "three-stdlib";
import type {
  AgentClass,
  AgentForecast,
  CameraPreset,
  HDMap,
  LidarColorMode,
  PlannedTrajectory,
} from "@/lib/types";
import { between, egoAt } from "@/lib/timeline";
import type { PointSet, Sweep, Timeline, Track } from "@/lib/timeline";

/** Playback position in frames, with a fraction. Read on every screen frame without re-rendering. */
export type PlayClock = React.RefObject<number>;

/** Right-handed AV (x=fwd, y=left, z=up) -> Three.js (x=fwd, y=up, z=-left). */
function avToThree(x: number, y: number, z: number): [number, number, number] {
  return [x, z, -y];
}

const CLASS_COLORS: Record<AgentClass, string> = {
  ego: "#e8e3d9",
  vehicle: "#f59e0b",
  pedestrian: "#ef4444",
  cyclist: "#84cc16",
  barrier: "#d97757",
};

const ACTION_COLORS: Record<PlannedTrajectory["action"], string> = {
  cruise: "#84cc16",
  nudge_left: "#f59e0b",
  nudge_right: "#f59e0b",
  yield: "#fbbf24",
  emergency_brake: "#ef4444",
};

function CameraRig({ preset }: { preset: CameraPreset }) {
  const { camera } = useThree();
  const controlsRef = useRef<OrbitControlsImpl | null>(null);
  const desiredPos = useRef(new THREE.Vector3(-14, 11, 10));
  const desiredTarget = useRef(new THREE.Vector3(10, 0.5, 0));
  const transitioning = useRef(false);

  useEffect(() => {
    if (preset === "chase") {
      desiredPos.current.set(-15, 10.5, 9.5);
      desiredTarget.current.set(11, 0.8, 0);
      transitioning.current = true;
    } else if (preset === "bev") {
      desiredPos.current.set(12, 46, 0.01);
      desiredTarget.current.set(12, 0, 0);
      transitioning.current = true;
    } else if (preset === "ego_roof") {
      desiredPos.current.set(0.2, 2.55, 0);
      desiredTarget.current.set(22, 0.9, 0);
      transitioning.current = true;
    }
  }, [preset]);

  useFrame((_, delta) => {
    if (!transitioning.current || !controlsRef.current) return;
    const t = Math.min(1, delta * 5.0);
    camera.position.lerp(desiredPos.current, t);
    controlsRef.current.target.lerp(desiredTarget.current, t);
    controlsRef.current.update();
    // Wait for the aim as well as the position: the first view starts in position, so checking only
    // that would stop the camera before it had turned to face the scene.
    if (
      camera.position.distanceTo(desiredPos.current) < 0.12 &&
      controlsRef.current.target.distanceTo(desiredTarget.current) < 0.12
    ) {
      transitioning.current = false;
    }
  });

  return (
    <OrbitControls
      ref={controlsRef}
      makeDefault
      enableDamping
      dampingFactor={0.08}
      maxPolarAngle={Math.PI * 0.48}
      minDistance={3}
      maxDistance={90}
      onStart={() => {
        transitioning.current = false;
      }}
    />
  );
}

const EgoVehicle3D = memo(function EgoVehicle3D({
  timeline,
  clock,
  action,
}: {
  timeline: Timeline;
  clock: PlayClock;
  action: PlannedTrajectory["action"];
}) {
  const carRef = useRef<THREE.Group>(null);
  const lidarRef = useRef<THREE.Group>(null);
  const pulseRef = useRef<THREE.Mesh>(null);
  const isBraking = action === "emergency_brake" || action === "yield";

  useFrame((state, delta) => {
    if (carRef.current) {
      const ego = egoAt(timeline, clock.current);
      carRef.current.position.set(...avToThree(ego.x, ego.y, 0));
      carRef.current.rotation.y = ego.yaw;
    }
    if (lidarRef.current) {
      lidarRef.current.rotation.y += delta * 9.0;
    }
    if (pulseRef.current) {
      const s = 1 + ((state.clock.elapsedTime * 1.4) % 1) * 7.5;
      pulseRef.current.scale.set(s, s, 1);
      const mat = pulseRef.current.material as THREE.MeshBasicMaterial;
      mat.opacity = Math.max(0, 0.35 * (1 - ((state.clock.elapsedTime * 1.4) % 1)));
    }
  });

  return (
    <group ref={carRef}>
      {/* Main lower chassis */}
      <mesh position={[0, 0.62, 0]} castShadow>
        <boxGeometry args={[4.55, 0.72, 1.92]} />
        <meshStandardMaterial color="#d8d3c8" metalness={0.45} roughness={0.32} />
      </mesh>
      {/* Tinted cabin canopy */}
      <mesh position={[-0.2, 1.2, 0]}>
        <boxGeometry args={[2.45, 0.56, 1.66]} />
        <meshStandardMaterial color="#181a1e" metalness={0.85} roughness={0.18} />
      </mesh>
      {/* Wheels */}
      {[
        [1.45, 0.36, 0.96],
        [1.45, 0.36, -0.96],
        [-1.45, 0.36, 0.96],
        [-1.45, 0.36, -0.96],
      ].map(([wx, wy, wz], idx) => (
        <mesh key={idx} position={[wx, wy, wz]} rotation={[Math.PI / 2, 0, 0]}>
          <cylinderGeometry args={[0.36, 0.36, 0.24, 18]} />
          <meshStandardMaterial color="#111214" roughness={0.85} />
        </mesh>
      ))}
      {/* Headlight bar */}
      <mesh position={[2.29, 0.68, 0]}>
        <boxGeometry args={[0.05, 0.14, 1.55]} />
        <meshBasicMaterial color="#fef3c7" />
      </mesh>
      {/* Brake light bar */}
      <mesh position={[-2.29, 0.72, 0]}>
        <boxGeometry args={[0.05, 0.16, 1.6]} />
        <meshBasicMaterial color={isBraking ? "#ff2b2b" : "#7f1d1d"} />
      </mesh>
      {/* Spinning rooftop 32-beam LiDAR dome */}
      <group ref={lidarRef} position={[-0.1, 1.62, 0]}>
        <mesh>
          <cylinderGeometry args={[0.24, 0.28, 0.24, 24]} />
          <meshStandardMaterial color="#1e2024" metalness={0.8} roughness={0.2} />
        </mesh>
        <mesh position={[0.22, 0.02, 0]}>
          <boxGeometry args={[0.1, 0.08, 0.14]} />
          <meshBasicMaterial color="#f59e0b" />
        </mesh>
      </group>
      {/* Subtle ground LiDAR scan ring */}
      <mesh ref={pulseRef} position={[0, 0.04, 0]} rotation={[-Math.PI / 2, 0, 0]}>
        <ringGeometry args={[1.6, 1.72, 48]} />
        <meshBasicMaterial color="#f59e0b" transparent opacity={0.25} side={THREE.DoubleSide} />
      </mesh>
    </group>
  );
});

const SEMANTIC_COLORS: Record<number, string> = {
  0: "#4a4843",
  1: "#f59e0b",
  2: "#ef4444",
  3: "#84cc16",
  5: "#d97757",
};

function pointColor(c: THREE.Color, mode: LidarColorMode, z: number, intensity: number, cls: number) {
  if (mode === "semantic") {
    c.set(SEMANTIC_COLORS[cls] ?? "#5c636e");
  } else if (mode === "height") {
    const h = Math.max(0, Math.min(1, (z + 0.1) / 3.2));
    c.setHSL(0.12 - h * 0.12, 0.85, 0.35 + h * 0.4);
  } else {
    const v = Math.max(0.15, Math.min(1, intensity));
    c.setRGB(v * 0.96, v * 0.72, v * 0.25);
  }
}

/** One set of buffers, refilled when the sweep changes. */
function LidarPointCloud({
  sweeps,
  timeline,
  clock,
  colorMode,
}: {
  sweeps: Sweep[];
  timeline: Timeline;
  clock: PlayClock;
  colorMode: LidarColorMode;
}) {
  const shown = useRef("");
  const geometry = useMemo(() => {
    const longest = (part: keyof Sweep) => Math.max(...sweeps.map((s) => s[part].xyz.length));
    const size = longest("fixed") + longest("moving");
    const geom = new THREE.BufferGeometry();
    geom.setAttribute("position", new THREE.BufferAttribute(new Float32Array(size), 3));
    geom.setAttribute("color", new THREE.BufferAttribute(new Float32Array(size), 3));
    geom.setDrawRange(0, 0);
    return geom;
  }, [sweeps]);

  useEffect(() => {
    shown.current = "";
    return () => geometry.dispose();
  }, [geometry]);

  useFrame(() => {
    const i = Math.min(Math.floor(clock.current), sweeps.length - 1);
    const scan = timeline.frames[i].scanFrame;
    const key = `${i}:${scan}:${colorMode}`;
    if (shown.current === key) return;
    shown.current = key;

    const position = geometry.getAttribute("position") as THREE.BufferAttribute;
    const color = geometry.getAttribute("color") as THREE.BufferAttribute;
    const c = new THREE.Color();
    let n = 0;
    const add = ({ xyz, info }: PointSet) => {
      for (let k = 0; k * 3 < xyz.length; k++, n++) {
        const z = xyz[k * 3 + 2];
        position.setXYZ(n, ...avToThree(xyz[k * 3], xyz[k * 3 + 1], z));
        pointColor(c, colorMode, z, info[k * 2], info[k * 2 + 1]);
        color.setXYZ(n, c.r, c.g, c.b);
      }
    };
    add(sweeps[scan].fixed);
    add(sweeps[i].moving);
    geometry.setDrawRange(0, n);
    position.needsUpdate = true;
    color.needsUpdate = true;
  });

  return (
    <points geometry={geometry} frustumCulled={false}>
      <pointsMaterial size={0.19} vertexColors sizeAttenuation transparent opacity={0.92} />
    </points>
  );
}

const HDMapLayer = memo(function HDMapLayer({ hdMap }: { hdMap: HDMap }) {
  return (
    <group>
      {hdMap.lanes.map((lane) => {
        if (lane.points.length < 2) return null;
        const pts = lane.points.map(([x, y, z]) => avToThree(x, y, z));
        const color =
          lane.lane_type === "bike"
            ? "#4d7c0f"
            : lane.lane_type === "turn_left" || lane.lane_type === "turn_right"
              ? "#92400e"
              : "#3b3e45";
        return (
          <Line
            key={lane.lane_id}
            points={pts}
            color={color}
            lineWidth={lane.lane_type === "bike" ? 1.8 : 1.3}
            dashed={lane.lane_type === "driving"}
            dashSize={1.2}
            gapSize={0.9}
          />
        );
      })}

      {hdMap.stop_lines.map((seg, idx) => {
        if (seg.length < 2) return null;
        const pts = seg.map(([x, y]) => avToThree(x, y, 0.04));
        return <Line key={`stop-${idx}`} points={pts} color="#e8e3d9" lineWidth={3} />;
      })}

      {hdMap.crosswalks.map((cw) => {
        if (cw.polygon.length < 4) return null;
        const xs = cw.polygon.map((p) => p[0]);
        const ys = cw.polygon.map((p) => p[1]);
        const cx = (Math.min(...xs) + Math.max(...xs)) * 0.5;
        const cy = (Math.min(...ys) + Math.max(...ys)) * 0.5;
        const lenX = Math.max(...xs) - Math.min(...xs);
        const lenY = Math.max(...ys) - Math.min(...ys);
        const [tx, ty, tz] = avToThree(cx, cy, 0.03);
        return (
          <mesh key={cw.crosswalk_id} position={[tx, ty, tz]} rotation={[-Math.PI / 2, 0, 0]}>
            <planeGeometry args={[lenX, lenY]} />
            <meshBasicMaterial color="#e8e3d9" transparent opacity={0.14} />
          </mesh>
        );
      })}
    </group>
  );
});

const UNIT_BOX = new THREE.BoxGeometry(1, 1, 1);
const UNIT_BOX_EDGES = new THREE.EdgesGeometry(UNIT_BOX);

/** One agent. It moves itself every screen frame; React only re-renders it when its label changes. */
const TrackBox = memo(function TrackBox({
  track,
  clock,
  label,
}: {
  track: Track;
  clock: PlayClock;
  label: string | null;
}) {
  const poseRef = useRef<THREE.Group>(null);
  const sizeRef = useRef<THREE.Group>(null);
  const arrowRef = useRef<THREE.Group>(null);
  const labelRef = useRef<THREE.Group>(null);
  const isCounterfactual = track.id.startsWith("cf-");
  const color = isCounterfactual ? "#ff3b30" : CLASS_COLORS[track.agentClass] || "#f59e0b";

  useFrame(() => {
    const i = Math.floor(clock.current);
    const from = track.boxes[i];
    if (!from || !poseRef.current) return;
    const box = between(from, track.boxes[i + 1], clock.current - i);
    const speed = Math.hypot(box.vx, box.vy);
    poseRef.current.position.set(...avToThree(box.x, box.y, box.z));
    poseRef.current.rotation.y = box.yaw;
    sizeRef.current?.scale.set(box.length, box.height, box.width);
    labelRef.current?.position.set(0, box.height * 0.65 + 0.35, 0);
    if (arrowRef.current) {
      arrowRef.current.visible = speed > 0.4;
      arrowRef.current.scale.x = Math.max(0.01, Math.min(5.5, speed * 0.45));
    }
  });

  return (
    <group ref={poseRef}>
      <group ref={sizeRef}>
        <mesh geometry={UNIT_BOX}>
          <meshStandardMaterial
            color={color}
            transparent
            opacity={isCounterfactual ? 0.36 : 0.16}
            roughness={0.4}
          />
        </mesh>
        <lineSegments geometry={UNIT_BOX_EDGES}>
          <lineBasicMaterial color={color} />
        </lineSegments>
      </group>
      {/* Velocity vector arrow */}
      <group ref={arrowRef} visible={false}>
        <Line points={ARROW} color={color} lineWidth={2.2} />
      </group>
      <group ref={labelRef}>
        {label && (
          <Html center distanceFactor={28}>
            <div
              className={`pointer-events-none whitespace-nowrap rounded border px-1.5 py-0.5 font-mono text-[10px] tracking-tight ${
                isCounterfactual
                  ? "border-coral bg-coral/25 text-bone"
                  : "border-carbon-700 bg-carbon-950/85 text-bone"
              }`}
            >
              {label}
            </div>
          </Html>
        )}
      </group>
    </group>
  );
});

const ARROW: [number, number, number][] = [
  [0, 0, 0],
  [1, 0, 0],
];
const LABEL_EVERY = 5; // frames between label updates, so speeds are readable

function TrackedBoxesLayer({
  timeline,
  frameIdx,
  clock,
  showLabels,
}: {
  timeline: Timeline;
  frameIdx: number;
  clock: PlayClock;
  showLabels: boolean;
}) {
  return (
    <group>
      {timeline.tracks.map((track) => {
        const now = track.boxes[frameIdx];
        if (!now) return null;
        // Speeds settle over the first few frames, so keep those labels live
        const read =
          (frameIdx >= LABEL_EVERY && track.boxes[frameIdx - (frameIdx % LABEL_EVERY)]) || now;
        const name = track.id.startsWith("cf-") ? "CF·HAZARD" : (track.id || "OBJ").toUpperCase();
        const label = `${name} · ${Math.hypot(read.vx, read.vy).toFixed(1)}m/s`;
        return (
          <TrackBox key={track.id} track={track} clock={clock} label={showLabels ? label : null} />
        );
      })}
    </group>
  );
}

const BACKGROUND = new THREE.Color("#0a0b0c");
const UNIT_RING = new THREE.RingGeometry(0.78, 1.0, 24);

/** Join paths into separate segments, so all of them can be drawn in one go. */
function toSegments(paths: { points: [number, number, number][]; color: THREE.Color }[]) {
  const points: [number, number, number][] = [];
  const colors: [number, number, number][] = [];
  for (const { points: pts, color } of paths) {
    for (let i = 1; i < pts.length; i++) {
      points.push(pts[i - 1], pts[i]);
      colors.push([color.r, color.g, color.b], [color.r, color.g, color.b]);
    }
  }
  return { points, colors };
}

const ForecastRibbonsLayer = memo(function ForecastRibbonsLayer({
  forecasts,
  showUncertainty,
}: {
  forecasts: AgentForecast[];
  showUncertainty: boolean;
}) {
  const { likeliest, others } = useMemo(() => {
    const paths = forecasts.flatMap((fc) =>
      fc.modes.slice(0, 6).map((mode, m) => ({
        first: m === 0,
        points: mode.waypoints.map(([x, y]) => avToThree(x, y, 0.14 + m * 0.02)),
        // Fainter means less likely
        color: BACKGROUND.clone().lerp(
          new THREE.Color(m === 0 ? forecastColor(fc) : "#d97757"),
          Math.max(0.18, Math.min(0.95, mode.probability * 1.6))
        ),
      }))
    );
    return {
      likeliest: toSegments(paths.filter((p) => p.first)),
      others: toSegments(paths.filter((p) => !p.first)),
    };
  }, [forecasts]);

  return (
    <group>
      {others.points.length > 0 && (
        <Line segments points={others.points} vertexColors={others.colors} lineWidth={1.3} />
      )}
      {likeliest.points.length > 0 && (
        <Line segments points={likeliest.points} vertexColors={likeliest.colors} lineWidth={2.8} />
      )}
      {showUncertainty &&
        forecasts.flatMap((fc) =>
          [9, 17, 24].map((step) => {
            const mode = fc.modes[0];
            const wp = mode?.waypoints[step];
            if (!wp) return null;
            const sx = Math.max(0.35, (mode.std_x[step] || 0.4) * 1.3);
            const sy = Math.max(0.35, (mode.std_y[step] || 0.4) * 1.3);
            return (
              <mesh
                key={`${fc.track_id}-${step}`}
                geometry={UNIT_RING}
                position={avToThree(wp[0], wp[1], 0.08)}
                rotation={[-Math.PI / 2, 0, 0]}
                scale={[sx, sy, 1]}
              >
                <meshBasicMaterial
                  color={forecastColor(fc)}
                  transparent
                  opacity={0.32}
                  side={THREE.DoubleSide}
                />
              </mesh>
            );
          })
        )}
    </group>
  );
});

function forecastColor(fc: AgentForecast): string {
  return fc.track_id.startsWith("cf-") ? "#ff3b30" : CLASS_COLORS[fc.agent_class] || "#d97757";
}

const EgoPlanCarpet = memo(function EgoPlanCarpet({ plan }: { plan: PlannedTrajectory }) {
  const ribbonGeom = useMemo(() => {
    const geom = new THREE.BufferGeometry();
    const wps = plan.waypoints;
    if (wps.length < 2) return geom;

    const halfW = 0.85;
    const verts: number[] = [];
    const indices: number[] = [];

    for (let i = 0; i < wps.length; i++) {
      const [x, y] = wps[i];
      const [txL, tyL, tzL] = avToThree(x, y + halfW, 0.07);
      const [txR, tyR, tzR] = avToThree(x, y - halfW, 0.07);
      verts.push(txL, tyL, tzL, txR, tyR, tzR);
      if (i < wps.length - 1) {
        const a = i * 2;
        const b = a + 1;
        const c = a + 2;
        const d = a + 3;
        indices.push(a, b, c, b, d, c);
      }
    }

    geom.setAttribute("position", new THREE.Float32BufferAttribute(verts, 3));
    geom.setIndex(indices);
    geom.computeVertexNormals();
    return geom;
  }, [plan]);

  useEffect(() => {
    return () => ribbonGeom.dispose();
  }, [ribbonGeom]);

  const color = ACTION_COLORS[plan.action] || "#84cc16";
  const centerPts = plan.waypoints.map(([x, y]) => avToThree(x, y, 0.11));

  return (
    <group>
      <mesh geometry={ribbonGeom}>
        <meshBasicMaterial color={color} transparent opacity={0.28} side={THREE.DoubleSide} />
      </mesh>
      {centerPts.length >= 2 && <Line points={centerPts} color={color} lineWidth={3.2} />}
    </group>
  );
});

/** Slides the road past the camera: the view keeps up with the car but stays level with its lane. */
function RollingWorld({
  timeline,
  clock,
  children,
}: {
  timeline: Timeline;
  clock: PlayClock;
  children: React.ReactNode;
}) {
  const ref = useRef<THREE.Group>(null);
  useFrame(() => {
    ref.current?.position.set(...avToThree(-egoAt(timeline, clock.current).x, -timeline.laneY, 0));
  });
  return <group ref={ref}>{children}</group>;
}

export interface WayframeViewport3DProps {
  hdMap: HDMap;
  timeline: Timeline;
  sweeps: Sweep[];
  clock: PlayClock;
  frameIdx: number;
  cameraPreset: CameraPreset;
  lidarColorMode: LidarColorMode;
  showLidar: boolean;
  showBoxes: boolean;
  showLabels: boolean;
  showForecasts: boolean;
  showUncertainty: boolean;
  showMap: boolean;
  dropModeActive: boolean;
  onDropObstacle: (x: number, y: number) => void;
}

export default function WayframeViewport3D(props: WayframeViewport3DProps) {
  const { timeline, clock, frameIdx } = props;
  const frame = timeline.frames[frameIdx];

  const handleGroundClick = (e: ThreeEvent<MouseEvent>) => {
    if (!props.dropModeActive) return;
    e.stopPropagation();
    // The view keeps the car at x = 0 and its lane at y = 0
    const ego = egoAt(timeline, clock.current);
    props.onDropObstacle(e.point.x + ego.x, -e.point.z + timeline.laneY);
  };

  return (
    <div
      className={`relative h-full w-full ${props.dropModeActive ? "cursor-crosshair" : "cursor-grab"}`}
    >
      <Canvas
        shadows
        camera={{ position: [-15, 10.5, 9.5], fov: 46, near: 0.2, far: 250 }}
        gl={{ antialias: true, powerPreference: "high-performance" }}
      >
        <color attach="background" args={["#0a0b0c"]} />
        <fog attach="fog" args={["#0a0b0c", 48, 125]} />
        <ambientLight intensity={0.65} />
        <directionalLight position={[18, 30, 14]} intensity={1.15} color="#fff7ed" />
        <directionalLight position={[-15, 12, -12]} intensity={0.35} color="#fbbf24" />

        <CameraRig preset={props.cameraPreset} />

        {/* Clickable ground plane for counterfactual obstacle injection */}
        <mesh
          rotation={[-Math.PI / 2, 0, 0]}
          position={[12, 0, 0]}
          onClick={handleGroundClick}
        >
          <planeGeometry args={[140, 140]} />
          <meshBasicMaterial transparent opacity={0} />
        </mesh>

        <RollingWorld timeline={timeline} clock={clock}>
          {/* Subtle spatial engineering grid */}
          <Grid
            position={[100, -0.02, 0]}
            args={[500, 200]}
            cellSize={2}
            cellThickness={0.5}
            cellColor="#1c1e22"
            sectionSize={10}
            sectionThickness={0.9}
            sectionColor="#2a2d33"
            fadeDistance={85}
          />
          <EgoVehicle3D timeline={timeline} clock={clock} action={frame.plan.action} />
          {props.showMap && <HDMapLayer hdMap={props.hdMap} />}
          {props.showLidar && (
            <LidarPointCloud
              sweeps={props.sweeps}
              timeline={timeline}
              clock={clock}
              colorMode={props.lidarColorMode}
            />
          )}
          {props.showBoxes && (
            <TrackedBoxesLayer
              timeline={timeline}
              frameIdx={frameIdx}
              clock={clock}
              showLabels={props.showLabels}
            />
          )}
          {props.showForecasts && (
            <ForecastRibbonsLayer
              forecasts={frame.forecasts}
              showUncertainty={props.showUncertainty}
            />
          )}
          <EgoPlanCarpet plan={frame.plan} />
        </RollingWorld>
      </Canvas>
    </div>
  );
}
