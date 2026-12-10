"use client";

import React, { useState } from "react";
import TryOnCanvas, { CameraPreset, MetalFinish } from "@/components/TryOnCanvas";
import {
  API_BASE,
  createAndRunSyntheticSession,
  EarAnchorsResponse,
  getReconstructionJob,
  getSessionAnchors,
  ReconstructionJob,
  uploadScan,
} from "@/lib/api";

async function waitForReconstruction(
  jobId: string,
  onProgress: (job: ReconstructionJob) => void
): Promise<void> {
  for (let attempt = 0; attempt < 300; attempt += 1) {
    const job = await getReconstructionJob(jobId);
    onProgress(job);
    if (job.stage === "completed") return;
    if (job.stage === "failed") {
      throw new Error(job.error_message || "Reconstruction failed.");
    }
    await new Promise((resolve) => window.setTimeout(resolve, 1000));
  }
  throw new Error("Reconstruction is taking longer than expected. Check the job status and try again.");
}

export default function StudioPage() {
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [headGlbUrl, setHeadGlbUrl] = useState<string | null>(null);
  const [anchors, setAnchors] = useState<EarAnchorsResponse | null>(null);
  const [earSide, setEarSide] = useState<"left" | "right">("left");
  const [target, setTarget] = useState<"lobe" | "helix">("lobe");
  const [metalFinish, setMetalFinish] = useState<MetalFinish>("yellow_gold");
  const [cameraPreset, setCameraPreset] = useState<CameraPreset>("left_ear");
  const [offsetMm, setOffsetMm] = useState<[number, number, number]>([0, 0, 0]);
  const [pickLandmarkMode, setPickLandmarkMode] = useState(false);
  const [loading, setLoading] = useState(false);
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [consent, setConsent] = useState(false);
  const [jobStatus, setJobStatus] = useState("");
  const [errorMessage, setErrorMessage] = useState("");

  const handleRunDemo = async () => {
    setLoading(true);
    setErrorMessage("");
    try {
      const session = await createAndRunSyntheticSession();
      setSessionId(session.id);
      setHeadGlbUrl(`${API_BASE}/storage/runs/${session.id}/reconstructed.glb`);
      setAnchors(await getSessionAnchors(session.id));
      setJobStatus("Synthetic reconstruction complete.");
    } catch (error) {
      setErrorMessage(error instanceof Error ? error.message : "Could not run the synthetic scan.");
    } finally {
      setLoading(false);
    }
  };

  const handleUpload = async () => {
    if (!uploadFile || !consent) return;
    if (uploadFile.size > 250 * 1024 * 1024) {
      setErrorMessage("Choose a photo or video smaller than 250 MB.");
      return;
    }

    setLoading(true);
    setErrorMessage("");
    setJobStatus("Uploading media...");
    try {
      const { session, job } = await uploadScan(uploadFile, consent);
      setSessionId(session.id);
      setJobStatus("Upload saved locally. Reconstructing the face...");
      await waitForReconstruction(job.id, (currentJob) => {
        setJobStatus(
          `Reconstruction ${currentJob.stage} (${currentJob.progress_pct}%).`
        );
      });
      setHeadGlbUrl(`${API_BASE}/storage/runs/${session.id}/reconstructed.glb`);
      setAnchors(await getSessionAnchors(session.id));
      setJobStatus("Face reconstruction complete. Adjust the ear anchor if needed.");
    } catch (error) {
      setErrorMessage(error instanceof Error ? error.message : "Could not reconstruct this upload.");
      setJobStatus("");
    } finally {
      setLoading(false);
    }
  };

  const handlePickPoint = async (xyz: [number, number, number]) => {
    if (!sessionId) return;
    const landmarkKey = target === "lobe" ? "lobe_tip" : "helix_apex";
    const res = await fetch(`${API_BASE}/api/v1/sessions/${sessionId}/anchors`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        [earSide]: {
          [landmarkKey]: { position_xyz: xyz },
        },
      }),
    });
    setAnchors(await res.json());
    setPickLandmarkMode(false);
  };

  const activeAnchor = anchors?.ears?.[earSide]?.targets?.[target] ?? null;

  return (
    <main style={{ maxWidth: 1200, margin: "0 auto", padding: "24px" }}>
      <header style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 20 }}>
        <div>
          <h1 style={{ margin: 0, fontSize: 24 }}>JewelFit 3D Try-On Studio</h1>
          <p style={{ margin: "4px 0 0", color: "#94a3b8", fontSize: 14 }}>
            Metric Ear Reconstruction &amp; 6-DoF Jewelry Placement
          </p>
        </div>
        <button
          onClick={handleRunDemo}
          disabled={loading}
          style={{
            padding: "10px 18px",
            borderRadius: 8,
            border: "none",
            background: "#f5c96b",
            color: "#111",
            fontWeight: 600,
            cursor: "pointer",
          }}
        >
          {loading ? "Reconstructing..." : "Run Synthetic Ear Scan"}
        </button>
      </header>

      <section
        aria-label="Upload a face photo or video"
        style={{
          marginBottom: 20,
          padding: 16,
          borderRadius: 12,
          background: "#161b22",
          display: "flex",
          flexWrap: "wrap",
          alignItems: "center",
          gap: 12,
        }}
      >
        <label style={{ flex: "1 1 260px" }}>
          <span style={{ display: "block", marginBottom: 6, fontSize: 13 }}>
            Upload a clear, front-facing photo or turntable video (max 250 MB)
          </span>
          <input
            type="file"
            accept="image/jpeg,image/png,image/webp,video/mp4,video/quicktime,video/x-msvideo,video/x-matroska,video/webm"
            onChange={(event) => {
              setUploadFile(event.target.files?.[0] ?? null);
              setErrorMessage("");
            }}
          />
        </label>
        <label style={{ flex: "1 1 320px", fontSize: 12, color: "#cbd5e1" }}>
          <input
            type="checkbox"
            checked={consent}
            onChange={(event) => setConsent(event.target.checked)}
            style={{ marginRight: 8 }}
          />
          I consent to local processing. My media is stored on this machine and is not sent to a third party.
        </label>
        <button
          type="button"
          onClick={handleUpload}
          disabled={loading || !uploadFile || !consent}
          style={{ padding: "10px 16px", borderRadius: 8 }}
        >
          {loading ? "Processing..." : "Upload & Reconstruct"}
        </button>
        {jobStatus && <p role="status" style={{ flexBasis: "100%", margin: 0 }}>{jobStatus}</p>}
        {errorMessage && (
          <p role="alert" style={{ flexBasis: "100%", margin: 0, color: "#fca5a5" }}>
            {errorMessage}
          </p>
        )}
      </section>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 300px", gap: 20 }}>
        <TryOnCanvas
          headGlbUrl={headGlbUrl}
          jewelryGlbUrl={null}
          anchor={activeAnchor}
          metalFinish={metalFinish}
          cameraPreset={cameraPreset}
          offsetMm={offsetMm}
          pickLandmarkMode={pickLandmarkMode}
          onPickPoint={handlePickPoint}
        />

        <aside style={{ background: "#161b22", padding: 16, borderRadius: 12, display: "flex", flexDirection: "column", gap: 14 }}>
          <div>
            <label style={{ fontSize: 12, color: "#94a3b8" }}>Ear Side &amp; Target</label>
            <div style={{ display: "flex", gap: 8, marginTop: 6 }}>
              <button onClick={() => { setEarSide("left"); setCameraPreset("left_ear"); }}>Left Ear</button>
              <button onClick={() => { setEarSide("right"); setCameraPreset("right_ear"); }}>Right Ear</button>
            </div>
            <div style={{ display: "flex", gap: 8, marginTop: 6 }}>
              <button onClick={() => setTarget("lobe")}>Lobe (Stud)</button>
              <button onClick={() => setTarget("helix")}>Helix (Cuff)</button>
            </div>
          </div>

          <div>
            <label style={{ fontSize: 12, color: "#94a3b8" }}>Metal Finish</label>
            <select
              value={metalFinish}
              onChange={(e) => setMetalFinish(e.target.value as MetalFinish)}
              style={{ width: "100%", marginTop: 6, padding: 6 }}
            >
              <option value="yellow_gold">18k Yellow Gold</option>
              <option value="white_gold">White Gold / Platinum</option>
              <option value="rose_gold">18k Rose Gold</option>
            </select>
          </div>

          <div>
            <label style={{ fontSize: 12, color: "#94a3b8" }}>Option A — Interactive Anchor Picker</label>
            <button
              onClick={() => setPickLandmarkMode((v) => !v)}
              style={{ width: "100%", marginTop: 6, padding: 8 }}
            >
              {pickLandmarkMode ? "Click on 3D Ear Now..." : "Pick Landmark on 3D Mesh"}
            </button>
          </div>

          <div>
            <label style={{ fontSize: 12, color: "#94a3b8" }}>Vertical Nudge (mm): {offsetMm[1]}</label>
            <input
              type="range"
              min={-5}
              max={5}
              step={0.5}
              value={offsetMm[1]}
              onChange={(e) => setOffsetMm([offsetMm[0], parseFloat(e.target.value), offsetMm[2]])}
              style={{ width: "100%" }}
            />
          </div>
        </aside>
      </div>
    </main>
  );
}
