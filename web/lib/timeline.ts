import type {
  AgentClass,
  AgentForecast,
  DrivenFrame,
  OrientedBox3D,
  PlannedTrajectory,
  Playback,
  Simulation,
} from "./types";

/** One agent over the whole drive; null where it was not seen. */
export interface Track {
  id: string;
  agentClass: AgentClass;
  boxes: (OrientedBox3D | null)[];
}

/** Points as flat [x, y, z] in world metres, with [intensity, class] pairs alongside. */
export interface PointSet {
  xyz: Float32Array;
  info: Float32Array;
}

export interface Sweep {
  fixed: PointSet; // road, buildings and barriers
  moving: PointSet; // cars and people
}

export interface TimelineFrame {
  ego: OrientedBox3D;
  boxes: OrientedBox3D[];
  forecasts: AgentForecast[];
  plan: PlannedTrajectory;
  /** Which sweep to take the road and buildings from. */
  scanFrame: number;
}

export interface Timeline {
  laneY: number;
  frames: TimelineFrame[];
  tracks: Track[];
}

const MOVING_CLASSES = new Set([1, 2, 3]);

export function unpackLidar(playback: Playback): Sweep[] {
  return playback.frames.map(({ lidar }) => {
    const groups: Record<"fixed" | "moving", { xyz: number[]; info: number[] }> = {
      fixed: { xyz: [], info: [] },
      moving: { xyz: [], info: [] },
    };
    for (let i = 0; i < lidar.length; i += 5) {
      const g = MOVING_CLASSES.has(lidar[i + 4]) ? groups.moving : groups.fixed;
      g.xyz.push(lidar[i] / 100, lidar[i + 1] / 100, lidar[i + 2] / 100);
      g.info.push(lidar[i + 3] / 100, lidar[i + 4]);
    }
    const pack = (g: { xyz: number[]; info: number[] }): PointSet => ({
      xyz: new Float32Array(g.xyz),
      info: new Float32Array(g.info),
    });
    return { fixed: pack(groups.fixed), moving: pack(groups.moving) };
  });
}

/** The recorded drive, replaced by the simulated one from the first dropped obstacle onwards. */
export function buildTimeline(playback: Playback, simulation: Simulation | null): Timeline {
  const drive: DrivenFrame[] = [...playback.frames];
  simulation?.frames.forEach((f) => {
    drive[f.frame_idx] = f;
  });

  const recordedX = playback.frames.map((f) => f.ego_pose.x);
  let forecasts: AgentForecast[] = [];
  let plan = drive[0].plan as PlannedTrajectory;
  const tracks = new Map<string, Track>();

  const frames = drive.map((f, i) => {
    forecasts = f.forecasts ?? forecasts;
    plan = f.plan ?? plan;
    for (const box of f.tracked_boxes) {
      const id = box.track_id ?? "";
      let track = tracks.get(id);
      if (!track) {
        track = { id, agentClass: box.agent_class, boxes: drive.map(() => null) };
        tracks.set(id, track);
      }
      track.boxes[i] = box;
    }
    // LiDAR was recorded from where the car drove without the obstacles, so when the car is somewhere
    // else, show the road as it was scanned from the nearest place
    let scanFrame = i;
    if (simulation && i >= simulation.frames[0].frame_idx) {
      const cost = (g: number) => Math.abs(recordedX[g] - f.ego_pose.x) + 0.001 * Math.abs(g - i);
      recordedX.forEach((_, g) => {
        if (cost(g) < cost(scanFrame)) scanFrame = g;
      });
    }
    return { ego: f.ego_pose, boxes: f.tracked_boxes, forecasts, plan, scanFrame };
  });

  // A distant agent can be misread at first, so go by what it looked like most of the time
  for (const track of tracks.values()) {
    const seen = new Map<AgentClass, number>();
    track.boxes.forEach((b) => b && seen.set(b.agent_class, (seen.get(b.agent_class) ?? 0) + 1));
    track.agentClass = [...seen].reduce((a, b) => (b[1] > a[1] ? b : a))[0];
  }

  return { laneY: playback.lane_y, frames, tracks: [...tracks.values()] };
}

/** Pose between two frames, so motion is smooth at any screen refresh rate. */
export function between(a: OrientedBox3D, b: OrientedBox3D | null | undefined, t: number): OrientedBox3D {
  if (!b) return a;
  const mix = (p: number, q: number) => p + (q - p) * t;
  let turn = b.yaw - a.yaw;
  turn = Math.atan2(Math.sin(turn), Math.cos(turn));
  // A box fitted back to front has not really spun round
  if (Math.abs(turn) > Math.PI / 2) turn = 0;
  return {
    ...a,
    x: mix(a.x, b.x),
    y: mix(a.y, b.y),
    z: mix(a.z, b.z),
    length: mix(a.length, b.length),
    width: mix(a.width, b.width),
    height: mix(a.height, b.height),
    vx: mix(a.vx, b.vx),
    vy: mix(a.vy, b.vy),
    yaw: a.yaw + turn * t,
  };
}

export function egoAt(timeline: Timeline, time: number): OrientedBox3D {
  const i = Math.min(Math.floor(time), timeline.frames.length - 1);
  return between(timeline.frames[i].ego, timeline.frames[i + 1]?.ego, time - i);
}
