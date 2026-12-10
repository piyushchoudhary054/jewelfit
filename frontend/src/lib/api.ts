export const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

export interface AnchorFrame {
  position_xyz: [number, number, number];
  normal_xyz: [number, number, number];
  up_xyz: [number, number, number];
}

export interface EarAnchorsResponse {
  template_used: string;
  units: string;
  ears: {
    left: { landmarks: Record<string, AnchorFrame>; targets: Record<string, AnchorFrame> };
    right: { landmarks: Record<string, AnchorFrame>; targets: Record<string, AnchorFrame> };
  };
}

export async function createAndRunSyntheticSession() {
  const sRes = await fetch(`${API_BASE}/api/v1/sessions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name: "Studio Try-On Session", source_type: "synthetic" }),
  });
  const session = await sRes.json();
  await fetch(`${API_BASE}/api/v1/sessions/${session.id}/jobs`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ run_sync: true, prefer_colmap: true }),
  });
  const updatedRes = await fetch(`${API_BASE}/api/v1/sessions/${session.id}`);
  return updatedRes.json();
}
