"use client";

import React, { useEffect, useMemo, useRef } from "react";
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
  OrientedBox3D,
  PlannedTrajectory,
} from "@/lib/types";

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

function EgoVehicle3D({ action }: { action: PlannedTrajectory["action"] }) {
  const lidarRef = useRef<THREE.Group>(null);
  const pulseRef = useRef<THREE.Mesh>(null);
  const isBraking = action === "emergency_brake" || action === "yield";

  useFrame((state, delta) => {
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
    <group position={[0, 0, 0]}>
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
}

function LidarPointCloud({
  points,
  colorMode,
}: {
  points: number[][];
  colorMode: LidarColorMode;
}) {
  const geometry = useMemo(() => {
    const geom = new THREE.BufferGeometry();
    const n = points.length;
    const positions = new Float32Array(n * 3);
    const colors = new Float32Array(n * 3);
    const c = new THREE.Color();

    for (let i = 0; i < n; i++) {
      const [x, y, z, inten = 0.5, sem = 0] = points[i];
      const [tx, ty, tz] = avToThree(x, y, z);
      positions[i * 3] = tx;
      positions[i * 3 + 1] = ty;
      positions[i * 3 + 2] = tz;

      if (colorMode === "semantic") {
        const s = Math.round(sem);
        if (s === 0) c.set("#4a4843");
        else if (s === 1) c.set("#f59e0b");
        else if (s === 2) c.set("#ef4444");
        else if (s === 3) c.set("#84cc16");
        else if (s === 5) c.set("#d97757");
        else c.set("#5c636e");
      } else if (colorMode === "height") {
        const h = Math.max(0, Math.min(1, (z + 0.1) / 3.2));
        c.setHSL(0.12 - h * 0.12, 0.85, 0.35 + h * 0.4);
      } else {
        const v = Math.max(0.15, Math.min(1, inten));
        c.setRGB(v * 0.96, v * 0.72, v * 0.25);
      }

      colors[i * 3] = c.r;
      colors[i * 3 + 1] = c.g;
      colors[i * 3 + 2] = c.b;
    }

    geom.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    geom.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    return geom;
  }, [points, colorMode]);

  useEffect(() => {
    return () => geometry.dispose();
  }, [geometry]);

  return (
    <points geometry={geometry}>
      <pointsMaterial size={0.19} vertexColors sizeAttenuation transparent opacity={0.92} />
    </points>
  );
}

function HDMapLayer({ hdMap, egoPose }: { hdMap: HDMap; egoPose: OrientedBox3D }) {
  return (
    <group>
      {hdMap.lanes.map((lane) => {
        if (lane.points.length < 2) return null;
        const pts = lane.points.map(([x, y, z]) => avToThree(x - egoPose.x, y - egoPose.y, z));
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
        const pts = seg.map(([x, y]) => avToThree(x - egoPose.x, y - egoPose.y, 0.04));
        return <Line key={`stop-${idx}`} points={pts} color="#e8e3d9" lineWidth={3} />;
      })}

      {hdMap.crosswalks.map((cw) => {
        if (cw.polygon.length < 4) return null;
        const xs = cw.polygon.map((p) => p[0] - egoPose.x);
        const ys = cw.polygon.map((p) => p[1] - egoPose.y);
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
}

function TrackedBoxesLayer({
  boxes,
  showLabels,
}: {
  boxes: OrientedBox3D[];
  showLabels: boolean;
}) {
  return (
    <group>
      {boxes.map((box, idx) => {
        const isCounterfactual = (box.track_id || "").startsWith("cf-");
        const color = isCounterfactual ? "#ff3b30" : CLASS_COLORS[box.agent_class] || "#f59e0b";
        const [tx, ty, tz] = avToThree(box.x, box.y, box.z);
        const speed = Math.hypot(box.vx, box.vy);
        const boxGeom = new THREE.BoxGeometry(box.length, box.height, box.width);
        const edgesGeom = new THREE.EdgesGeometry(boxGeom);
        boxGeom.dispose();

        return (
          <group key={box.track_id || `box-${idx}`} position={[tx, ty, tz]} rotation={[0, box.yaw, 0]}>
            <mesh>
              <boxGeometry args={[box.length, box.height, box.width]} />
              <meshStandardMaterial
                color={color}
                transparent
                opacity={isCounterfactual ? 0.36 : 0.16}
                roughness={0.4}
              />
            </mesh>
            <lineSegments geometry={edgesGeom}>
              <lineBasicMaterial color={color} />
            </lineSegments>
            {/* Velocity vector arrow */}
            {speed > 0.4 && (
              <Line
                points={[
                  [0, 0, 0],
                  [Math.min(5.5, speed * 0.45), 0, 0],
                ]}
                color={color}
                lineWidth={2.2}
              />
            )}
            {showLabels && (
              <Html position={[0, box.height * 0.65 + 0.35, 0]} center distanceFactor={28}>
                <div
                  className={`pointer-events-none whitespace-nowrap rounded border px-1.5 py-0.5 font-mono text-[10px] tracking-tight ${
                    isCounterfactual
                      ? "border-coral bg-coral/25 text-bone"
                      : "border-carbon-700 bg-carbon-950/85 text-bone"
                  }`}
                >
                  {isCounterfactual ? "CF·HAZARD" : (box.track_id || "OBJ").toUpperCase()} ·{" "}
                  {speed.toFixed(1)}m/s
                </div>
              </Html>
            )}
          </group>
        );
      })}
    </group>
  );
}

function ForecastRibbonsLayer({
  forecasts,
  showUncertainty,
}: {
  forecasts: AgentForecast[];
  showUncertainty: boolean;
}) {
  return (
    <group>
      {forecasts.map((fc) => {
        const isCf = fc.track_id.startsWith("cf-");
        const baseColor = isCf ? "#ff3b30" : CLASS_COLORS[fc.agent_class] || "#d97757";
        return (
          <group key={`fc-${fc.track_id}`}>
            {fc.modes.slice(0, 6).map((mode, mIdx) => {
              if (mode.waypoints.length < 2) return null;
              const pts = mode.waypoints.map(([x, y]) => avToThree(x, y, 0.14 + mIdx * 0.02));
              const opacity = Math.max(0.18, Math.min(0.95, mode.probability * 1.6));
              return (
                <group key={`${fc.track_id}-m${mIdx}`}>
                  <Line
                    points={pts}
                    color={mIdx === 0 ? baseColor : "#d97757"}
                    lineWidth={mIdx === 0 ? 2.8 : 1.3}
                    transparent
                    opacity={opacity}
                  />
                  {showUncertainty &&
                    mIdx === 0 &&
                    [9, 17, 24].map((step) => {
                      const wp = mode.waypoints[step];
                      if (!wp) return null;
                      const sx = Math.max(0.35, (mode.std_x[step] || 0.4) * 1.3);
                      const sy = Math.max(0.35, (mode.std_y[step] || 0.4) * 1.3);
                      const [ux, uy, uz] = avToThree(wp[0], wp[1], 0.08);
                      return (
                        <mesh
                          key={`u-${step}`}
                          position={[ux, uy, uz]}
                          rotation={[-Math.PI / 2, 0, 0]}
                          scale={[sx, sy, 1]}
                        >
                          <ringGeometry args={[0.78, 1.0, 24]} />
                          <meshBasicMaterial
                            color={baseColor}
                            transparent
                            opacity={0.32}
                            side={THREE.DoubleSide}
                          />
                        </mesh>
                      );
                    })}
                </group>
              );
            })}
          </group>
        );
      })}
    </group>
  );
}

function EgoPlanCarpet({
  plan,
  baselinePlan,
}: {
  plan: PlannedTrajectory;
  baselinePlan?: PlannedTrajectory | null;
}) {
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
  const basePts = baselinePlan?.waypoints.map(([x, y]) => avToThree(x, y, 0.09));

  return (
    <group>
      <mesh geometry={ribbonGeom}>
        <meshBasicMaterial color={color} transparent opacity={0.28} side={THREE.DoubleSide} />
      </mesh>
      {centerPts.length >= 2 && <Line points={centerPts} color={color} lineWidth={3.2} />}
      {basePts && basePts.length >= 2 && (
        <Line
          points={basePts}
          color="#9d9689"
          lineWidth={1.6}
          dashed
          dashSize={0.9}
          gapSize={0.6}
        />
      )}
    </group>
  );
}

export interface WayframeViewport3DProps {
  hdMap: HDMap;
  egoPose: OrientedBox3D;
  lidarPoints: number[][];
  trackedBoxes: OrientedBox3D[];
  forecasts: AgentForecast[];
  plan: PlannedTrajectory;
  baselinePlan?: PlannedTrajectory | null;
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
  const handleGroundClick = (e: ThreeEvent<MouseEvent>) => {
    if (!props.dropModeActive) return;
    e.stopPropagation();
    // Three.js (x, y, z) -> AV (x = tx, y = -tz)
    const avX = Number(e.point.x.toFixed(2));
    const avY = Number((-e.point.z).toFixed(2));
    props.onDropObstacle(avX, avY);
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

        {/* Subtle spatial engineering grid */}
        <Grid
          position={[12, -0.02, 0]}
          args={[140, 140]}
          cellSize={2}
          cellThickness={0.5}
          cellColor="#1c1e22"
          sectionSize={10}
          sectionThickness={0.9}
          sectionColor="#2a2d33"
          fadeDistance={85}
        />

        {/* Clickable ground plane for counterfactual obstacle injection */}
        <mesh
          rotation={[-Math.PI / 2, 0, 0]}
          position={[12, 0, 0]}
          onClick={handleGroundClick}
        >
          <planeGeometry args={[140, 140]} />
          <meshBasicMaterial transparent opacity={0} />
        </mesh>

        <EgoVehicle3D action={props.plan.action} />

        {props.showMap && <HDMapLayer hdMap={props.hdMap} egoPose={props.egoPose} />}
        {props.showLidar && (
          <LidarPointCloud points={props.lidarPoints} colorMode={props.lidarColorMode} />
        )}
        {props.showBoxes && (
          <TrackedBoxesLayer boxes={props.trackedBoxes} showLabels={props.showLabels} />
        )}
        {props.showForecasts && (
          <ForecastRibbonsLayer
            forecasts={props.forecasts}
            showUncertainty={props.showUncertainty}
          />
        )}
        <EgoPlanCarpet plan={props.plan} baselinePlan={props.baselinePlan} />
      </Canvas>
    </div>
  );
}
