import type {
  CounterfactualObstacle,
  EvalReports,
  FrameBundle,
  SceneDetail,
  SceneMetadata,
} from "./types";

const API_BASE =
  typeof window !== "undefined"
    ? process.env.NEXT_PUBLIC_API_URL || `http://${window.location.hostname}:8000`
    : process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

async function fetchJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
  });
  if (!res.ok) {
    throw new Error(`API ${path} failed (${res.status})`);
  }
  return res.json() as Promise<T>;
}

export async function fetchScenes(): Promise<SceneMetadata[]> {
  const data = await fetchJson<{ scenes: SceneMetadata[] }>("/api/scenes");
  return data.scenes;
}

export async function fetchSceneDetail(sceneId: string): Promise<SceneDetail> {
  return fetchJson<SceneDetail>(`/api/scenes/${sceneId}`);
}

export async function fetchSceneFrame(sceneId: string, frameIdx: number): Promise<FrameBundle> {
  return fetchJson<FrameBundle>(`/api/scenes/${sceneId}/frames/${frameIdx}`);
}

export async function postCounterfactual(
  sceneId: string,
  frameIdx: number,
  obstacles: CounterfactualObstacle[]
): Promise<{
  injected_boxes: FrameBundle["tracked_boxes"];
  tracked_boxes: FrameBundle["tracked_boxes"];
  forecasts: FrameBundle["forecasts"];
  baseline_plan: FrameBundle["plan"];
  plan: FrameBundle["plan"];
  candidates: FrameBundle["candidates"];
  inference_ms: number;
}> {
  return fetchJson(`/api/scenes/${sceneId}/frames/${frameIdx}/counterfactual`, {
    method: "POST",
    body: JSON.stringify({ obstacles }),
  });
}

export async function fetchEvals(): Promise<EvalReports> {
  return fetchJson<EvalReports>("/api/evals");
}
