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
  nose?: Record<string, AnchorFrame>;
  neck?: { neck_chain_curve?: AnchorFrame[] };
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

export type GuidedView =
  | "front"
  | "left_45"
  | "right_45"
  | "left_profile"
  | "right_profile"
  | "left_ear_closeup"
  | "right_ear_closeup"
  | "nose_closeup"
  | "neck_upper_chest";
export type EarAnnotationTarget =
  | "lobe_tip"
  | "tragus"
  | "ear_attachment"
  | "helix_apex"
  | "helix_reference";

export const LEGACY_GUIDED_VIEW_NAMES: GuidedView[] = [
  "front",
  "left_45",
  "right_45",
];
export const FULL_GUIDED_VIEW_NAMES: GuidedView[] = [
  ...LEGACY_GUIDED_VIEW_NAMES,
  "left_profile",
  "right_profile",
  "left_ear_closeup",
  "right_ear_closeup",
  "nose_closeup",
  "neck_upper_chest",
];
export type AttachmentTarget =
  | "lobe"
  | "helix"
  | "nose_pin_left"
  | "nose_pin_right"
  | "nose_septum"
  | "neck_chain_curve";

export interface SavedAvatar {
  session_id: string;
  name: string;
  status: string;
  created_at: string;
  head_url: string;
  texture_url: string;
  landmarks_url: string;
  anchors_url: string;
  quality_report_url: string;
  appearance_url: string;
}

export interface JewelryAsset {
  id: string;
  name: string;
  category: string;
  glb_url: string;
  default_scale_mm: number;
  anchor_target: AttachmentTarget;
}

export interface TryOnRenderRequest {
  jewelry_id: string;
  slot: "left_ear" | "right_ear" | "nose_pin" | "nose_ring" | "neck_chain";
  metal_finish: string;
  size_scale: number;
  cloud_consent: boolean;
  body_template: "male" | "female";
  mask_center_uv?: [number, number] | null;
}

export interface TryOnRenderResponse {
  status: "cached" | "generated" | "fallback" | "offline";
  cache_hit: boolean;
  image_url: string | null;
  fallback: boolean;
  fallback_reason: string | null;
  studio_before_url?: string | null;
  studio_after_url?: string | null;
  body_template?: "male" | "female" | null;
  mask_url?: string | null;
  jewel_ref_url?: string | null;
  head_pose?: Record<string, number> | null;
  mask_meta?: Record<string, unknown> | null;
  model?: string | null;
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
  body_template: "male" | "female";
  body_template_auto: "male" | "female";
  body_template_manual: boolean;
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

export async function getSavedAvatars(): Promise<SavedAvatar[]> {
  const response = await fetch(`${API_BASE}/api/v1/avatars`);
  if (!response.ok) throw await responseError(response);
  return response.json();
}

export async function getSavedAvatarAnchors(sessionId: string): Promise<EarAnchorsResponse> {
  const response = await fetch(`${API_BASE}/storage/runs/${sessionId}/anchors.json`);
  if (!response.ok) throw await responseError(response);
  return response.json();
}

export async function uploadScan(
  files: File[],
  consent: boolean,
  viewNames?: GuidedView[],
): Promise<UploadedScanResponse> {
  const formData = new FormData();
  formData.append("consent", String(consent));
  if (files.length === 1) {
    formData.append("file", files[0]);
    formData.append("name", files[0].name.replace(/\.[^.]+$/, ""));
  } else if (files.length === 3 || files.length === 9) {
    files.forEach((file) => formData.append("files", file));
    const names = viewNames ?? (
      files.length === 9 ? FULL_GUIDED_VIEW_NAMES : LEGACY_GUIDED_VIEW_NAMES
    );
    names.forEach((viewName) => formData.append("view_names", viewName));
    formData.append("name", "Guided multi-view capture");
  } else {
    throw new Error("Choose one photo/video, three legacy views, or nine full views.");
  }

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

export async function deleteSessionAnnotation(
  sessionId: string,
  side: "left" | "right",
  name: EarAnnotationTarget,
): Promise<EarAnchorsResponse> {
  const response = await fetch(`${API_BASE}/api/v1/sessions/${sessionId}/anchors`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ delete: { [side]: [name] } }),
  });
  if (!response.ok) throw await responseError(response);
  return response.json();
}

export async function getSessionAppearance(sessionId: string): Promise<AppearanceProfile> {
  const response = await fetch(`${API_BASE}/api/v1/sessions/${sessionId}/appearance`);
  if (!response.ok) throw await responseError(response);
  return response.json();
}

export async function renderPhotorealisticTryOn(
  sessionId: string,
  request: TryOnRenderRequest,
): Promise<TryOnRenderResponse> {
  const response = await fetch(
    `${API_BASE}/api/v1/sessions/${sessionId}/tryon-render`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(request),
    },
  );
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
