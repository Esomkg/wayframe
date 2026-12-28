export type AgentClass = "ego" | "vehicle" | "pedestrian" | "cyclist" | "barrier";

export interface OrientedBox3D {
  x: number;
  y: number;
  z: number;
  length: number;
  width: number;
  height: number;
  yaw: number;
  vx: number;
  vy: number;
  agent_class: AgentClass;
  confidence: number;
  track_id?: string | null;
}

export interface TrajectoryMode {
  probability: number;
  waypoints: [number, number][];
  std_x: number[];
  std_y: number[];
}

export interface AgentForecast {
  track_id: string;
  agent_class: AgentClass;
  modes: TrajectoryMode[];
}

export interface LanePolyline {
  lane_id: string;
  lane_type: "driving" | "turn_left" | "turn_right" | "bike" | "shoulder";
  points: [number, number, number][];
  speed_limit_mps: number;
}

export interface Crosswalk {
  crosswalk_id: string;
  polygon: [number, number][];
}

export interface HDMap {
  lanes: LanePolyline[];
  crosswalks: Crosswalk[];
  stop_lines: [number, number][][];
}

export interface PlannedTrajectory {
  waypoints: [number, number, number][];
  lateral_offset_m: number;
  target_speed_mps: number;
  min_ttc_s: number;
  min_clearance_m: number;
  max_jerk_mps3: number;
  action: "cruise" | "yield" | "nudge_left" | "nudge_right" | "emergency_brake";
  is_safe: boolean;
  cost: number;
}

export interface SceneMetadata {
  scene_id: string;
  name: string;
  description: string;
  city: string;
  num_frames: number;
  dt_s: number;
  num_lanes: number;
}

export interface SceneDetail extends SceneMetadata {
  hd_map: HDMap;
}

/** One moment of a drive, in world coordinates. Plans and forecasts come only when the car replans. */
export interface DrivenFrame {
  frame_idx: number;
  ego_pose: OrientedBox3D;
  tracked_boxes: OrientedBox3D[];
  forecasts: AgentForecast[] | null;
  plan: PlannedTrajectory | null;
}

export interface Playback {
  scene_id: string;
  lane_y: number;
  /** `lidar` is flat groups of five: x, y, z in cm, intensity in %, class. */
  frames: (DrivenFrame & { lidar: number[] })[];
}

export type Outcome = "hit" | "stopped" | "steered" | "slowed" | "unaffected";

/** The drive from the first dropped obstacle onwards. */
export interface Simulation {
  frames: DrivenFrame[];
  outcome: Outcome;
  closest_m: number;
  hit_frame: number | null;
  inference_ms: number;
}

export type ObstacleKind = "jaywalker" | "stalled_vehicle" | "cut_in" | "construction_cone";

/** An obstacle fixed to the road, in world coordinates, from the moment it was dropped. */
export interface PlacedObstacle {
  obstacle_id: string;
  kind: ObstacleKind;
  x: number;
  y: number;
  from_frame: number;
}

export interface EvalReports {
  eval_gate?: {
    passed: boolean;
    failures: string[];
    metrics: {
      forecasting: {
        minADE_6: number;
        minFDE_6: number;
        miss_rate_2m: number;
        brier_minFDE: number;
      };
      tracking: {
        mota: number;
        recall: number;
        id_switches: number;
      };
      safety: {
        safe_plans: number;
        scenarios_evaluated: number;
        collision_rate: number;
      };
    };
  };
  onnx_parity?: {
    model_size_mb: number;
    p50_latency_ms_batch4: number;
    p95_latency_ms_batch4: number;
    parity_passed: boolean;
  };
}

export type CameraPreset = "chase" | "bev" | "ego_roof" | "orbit";
export type LidarColorMode = "semantic" | "height" | "intensity";
