import type {
  EvalReports,
  PlacedObstacle,
  Playback,
  SceneDetail,
  SceneMetadata,
  Simulation,
} from "./types";

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "";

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

export async function fetchPlayback(sceneId: string): Promise<Playback> {
  return fetchJson<Playback>(`/api/scenes/${sceneId}/playback`);
}

export async function simulateObstacles(
  sceneId: string,
  obstacles: PlacedObstacle[]
): Promise<Simulation> {
  return fetchJson<Simulation>(`/api/scenes/${sceneId}/simulate`, {
    method: "POST",
    body: JSON.stringify({ obstacles }),
  });
}

export async function fetchEvals(): Promise<EvalReports> {
  return fetchJson<EvalReports>("/api/evals");
}
