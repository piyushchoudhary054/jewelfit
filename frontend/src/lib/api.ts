export const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

export interface AnchorFrame {
  position_xyz: [number, number, number];
  normal_xyz: [number, number, number];
  up_xyz: [number, number, number];
}

export interface EarAnchorsResponse {
  template_used: string;
  units: string;
  photo_anchors_2d?: Record<"left" | "right", Record<"lobe" | "helix", [number, number]>> | null;
  ears: {
    left: { landmarks: Record<string, AnchorFrame>; targets: Record<string, AnchorFrame> };
    right: { landmarks: Record<string, AnchorFrame>; targets: Record<string, AnchorFrame> };
  };
}

export interface ReconstructionJob {
  id: string;
  session_id: string;
  stage: string;
  progress_pct: number;
  error_message: string | null;
}

export interface UploadedScanResponse {
  session: {
    id: string;
    name: string;
  };
  job: ReconstructionJob;
}

export interface JewelryAsset {
  id: string;
  name: string;
  category: string;
  glb_url: string;
  default_scale_mm: number;
  anchor_target: "lobe" | "helix";
}

export interface AppearanceProfile {
  face_type: "oval" | "round" | "square" | "heart" | "oblong";
  face_ratios: Record<string, number>;
  skin_rgb: [number, number, number] | number[];
  skin_hex: string;
  hair_length: "short" | "long";
  hair_color_rgb: [number, number, number] | number[];
  hair_color_hex: string;
  hairstyle_selection: "auto" | "short" | "long";
  applied_hair_length: "short" | "long";
  head_pose: { yaw_deg: number; pitch_deg: number; roll_deg: number };
  visible_ear?: "left" | "right" | "both";
  photo_projection: [
    [number, number],
    [number, number],
    [number, number],
    [number, number],
  ] | null;
  photo_anchors_2d?: Record<"left" | "right", Record<"lobe" | "helix", [number, number]>> | null;
  interocular_px?: number | null;
  face_width_px?: number | null;
  interocular_to_face_width?: number | null;
  face_width_norm?: number | null;
  reference_image_size?: { width: number; height: number } | null;
  reference_image_name: string | null;
}

async function responseError(response: Response): Promise<Error> {
  const body = await response.json().catch(() => null);
  return new Error(body?.detail || `Request failed (${response.status}).`);
}

export async function createAndRunSyntheticSession() {
  const sRes = await fetch(`${API_BASE}/api/v1/sessions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name: "Studio Try-On Session", source_type: "synthetic" }),
  });
  if (!sRes.ok) throw await responseError(sRes);
  const session = await sRes.json();
  const jobRes = await fetch(`${API_BASE}/api/v1/sessions/${session.id}/jobs`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ run_sync: true, prefer_colmap: true }),
  });
  if (!jobRes.ok) throw await responseError(jobRes);
  const updatedRes = await fetch(`${API_BASE}/api/v1/sessions/${session.id}`);
  if (!updatedRes.ok) throw await responseError(updatedRes);
  return updatedRes.json();
}

export async function getJewelryAssets(): Promise<JewelryAsset[]> {
  const response = await fetch(`${API_BASE}/api/v1/assets`);
  if (!response.ok) throw await responseError(response);
  return response.json();
}

export async function uploadScan(file: File, consent: boolean): Promise<UploadedScanResponse> {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("consent", String(consent));
  formData.append("name", file.name.replace(/\.[^.]+$/, ""));

  const response = await fetch(`${API_BASE}/api/v1/sessions/upload`, {
    method: "POST",
    body: formData,
  });
  if (!response.ok) throw await responseError(response);
  return response.json();
}

export async function getReconstructionJob(jobId: string): Promise<ReconstructionJob> {
  const response = await fetch(`${API_BASE}/api/v1/jobs/${jobId}`);
  if (!response.ok) throw await responseError(response);
  return response.json();
}

export async function getSessionAnchors(sessionId: string): Promise<EarAnchorsResponse> {
  const response = await fetch(`${API_BASE}/api/v1/sessions/${sessionId}/anchors`);
  if (!response.ok) throw await responseError(response);
  return response.json();
}

export async function getSessionAppearance(sessionId: string): Promise<AppearanceProfile> {
  const response = await fetch(`${API_BASE}/api/v1/sessions/${sessionId}/appearance`);
  if (!response.ok) throw await responseError(response);
  return response.json();
}

export async function updateSessionHairstyle(
  sessionId: string,
  hairstyle: "auto" | "short" | "long"
): Promise<AppearanceProfile> {
  const response = await fetch(`${API_BASE}/api/v1/sessions/${sessionId}/hairstyle`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ hairstyle }),
  });
  if (!response.ok) throw await responseError(response);
  return response.json();
}
