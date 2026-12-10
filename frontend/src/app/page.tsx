"use client";

import React, { useEffect, useRef, useState } from "react";
import TryOnCanvas, { CameraPreset, MetalFinish } from "@/components/TryOnCanvas";
import {
  API_BASE,
  AppearanceProfile,
  createAndRunSyntheticSession,
  EarAnchorsResponse,
  getJewelryAssets,
  getReconstructionJob,
  getSessionAppearance,
  getSessionAnchors,
  JewelryAsset,
  ReconstructionJob,
  updateSessionHairstyle,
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
  const captureVideoRef = useRef<HTMLVideoElement | null>(null);
  const captureStreamRef = useRef<MediaStream | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const recordingChunksRef = useRef<Blob[]>([]);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [headGlbUrl, setHeadGlbUrl] = useState<string | null>(null);
  const [anchors, setAnchors] = useState<EarAnchorsResponse | null>(null);
  const [earSide, setEarSide] = useState<"left" | "right">("left");
  const [target, setTarget] = useState<"lobe" | "helix">("lobe");
  const [jewelryAssets, setJewelryAssets] = useState<JewelryAsset[]>([]);
  const [selectedAssetId, setSelectedAssetId] = useState("");
  const [appearance, setAppearance] = useState<AppearanceProfile | null>(null);
  const [hairstyle, setHairstyle] = useState<"auto" | "short" | "long">("auto");
  const [metalFinish, setMetalFinish] = useState<MetalFinish>("yellow_gold");
  const [cameraPreset, setCameraPreset] = useState<CameraPreset>("left_ear");
  const [offsetMm, setOffsetMm] = useState<[number, number, number]>([0, 0, 0]);
  const [pickLandmarkMode, setPickLandmarkMode] = useState(false);
  const [loading, setLoading] = useState(false);
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [consent, setConsent] = useState(false);
  const [jobStatus, setJobStatus] = useState("");
  const [errorMessage, setErrorMessage] = useState("");
  const [cameraActive, setCameraActive] = useState(false);
  const [recording, setRecording] = useState(false);
  const [recordingSeconds, setRecordingSeconds] = useState(0);

  useEffect(() => {
    return () => {
      const recorder = recorderRef.current;
      if (recorder?.state === "recording") {
        recorder.ondataavailable = null;
        recorder.onstop = null;
        recorder.stop();
      }
      captureStreamRef.current?.getTracks().forEach((track) => track.stop());
    };
  }, []);

  useEffect(() => {
    let active = true;
    getJewelryAssets()
      .then((assets) => {
        if (!active) return;
        setJewelryAssets(assets);
        const defaultAsset = assets.find((asset) => asset.anchor_target === "lobe") ?? assets[0];
        if (defaultAsset) {
          setSelectedAssetId(defaultAsset.id);
          setTarget(defaultAsset.anchor_target);
        }
      })
      .catch((error: unknown) => {
        if (active) {
          setErrorMessage(error instanceof Error ? error.message : "Could not load jewelry assets.");
        }
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (recordingSeconds >= 60 && recorderRef.current?.state === "recording") {
      recorderRef.current.stop();
    }
  }, [recordingSeconds]);

  useEffect(() => {
    if (!recording) return;
    const timer = window.setInterval(() => {
      setRecordingSeconds((seconds) => seconds + 1);
    }, 1000);
    return () => window.clearInterval(timer);
  }, [recording]);

  const startCamera = async () => {
    setErrorMessage("");
    if (!navigator.mediaDevices?.getUserMedia) {
      setErrorMessage("Camera capture is not available in this browser.");
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          facingMode: "user",
          width: { ideal: 1024, max: 1024 },
          height: { ideal: 768, max: 1024 },
        },
      });
      captureStreamRef.current = stream;
      if (!captureVideoRef.current) {
        stream.getTracks().forEach((track) => track.stop());
        captureStreamRef.current = null;
        throw new Error("Camera preview could not be initialized.");
      }
      captureVideoRef.current.srcObject = stream;
      await captureVideoRef.current.play();
      setCameraActive(true);
      setJobStatus("Camera ready. Capture a photo or record a short turntable video.");
    } catch (error) {
      captureStreamRef.current?.getTracks().forEach((track) => track.stop());
      captureStreamRef.current = null;
      setCameraActive(false);
      setErrorMessage(error instanceof Error ? error.message : "Could not access the camera.");
    }
  };

  const stopCamera = () => {
    captureStreamRef.current?.getTracks().forEach((track) => track.stop());
    captureStreamRef.current = null;
    if (captureVideoRef.current) captureVideoRef.current.srcObject = null;
    setCameraActive(false);
    setJobStatus("");
  };

  const capturePhoto = () => {
    const video = captureVideoRef.current;
    if (!video || !video.videoWidth || !video.videoHeight) {
      setErrorMessage("Wait for the camera preview before capturing.");
      return;
    }

    const scale = Math.min(1, 1024 / Math.max(video.videoWidth, video.videoHeight));
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(video.videoWidth * scale);
    canvas.height = Math.round(video.videoHeight * scale);
    const context = canvas.getContext("2d");
    if (!context) {
      setErrorMessage("Could not prepare the captured photo.");
      return;
    }
    context.drawImage(video, 0, 0, canvas.width, canvas.height);
    canvas.toBlob((blob) => {
      if (!blob) {
        setErrorMessage("Could not encode the captured photo.");
        return;
      }
      const file = new File([blob], `jewelfit_capture_${Date.now()}.jpg`, {
        type: "image/jpeg",
      });
      setUploadFile(file);
      setErrorMessage("");
      setJobStatus("Photo captured locally. Confirm consent, then upload it for reconstruction.");
    }, "image/jpeg", 0.92);
  };

  const startRecording = () => {
    const stream = captureStreamRef.current;
    if (!stream || !("MediaRecorder" in window)) {
      setErrorMessage("Video recording is not supported by this browser.");
      return;
    }

    try {
      const mimeType = [
        "video/webm;codecs=vp8",
        "video/webm",
        "video/mp4",
      ].find((candidate) => MediaRecorder.isTypeSupported(candidate));
      const recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
      recordingChunksRef.current = [];
      recorder.ondataavailable = (event) => {
        if (event.data.size) recordingChunksRef.current.push(event.data);
      };
      recorder.onerror = () => {
        setErrorMessage("Camera recording failed. Try capturing a photo instead.");
      };
      recorder.onstop = () => {
        const type = recorder.mimeType || "video/webm";
        const videoFile = new File(
          recordingChunksRef.current,
          `jewelfit_capture_${Date.now()}.${type.includes("mp4") ? "mp4" : "webm"}`,
          { type }
        );
        recorderRef.current = null;
        setRecording(false);
        setRecordingSeconds(0);
        if (!videoFile.size) {
          setErrorMessage("The camera recording was empty.");
          return;
        }
        if (videoFile.size > 250 * 1024 * 1024) {
          setErrorMessage("Recording exceeded 250 MB. Try a shorter video.");
          return;
        }
        setUploadFile(videoFile);
        setErrorMessage("");
        setJobStatus("Video captured locally. Confirm consent, then upload it for reconstruction.");
      };
      recorder.start(500);
      recorderRef.current = recorder;
      setRecordingSeconds(0);
      setRecording(true);
      setJobStatus("Recording. Slowly turn your head to show both sides.");
    } catch (error) {
      setErrorMessage(error instanceof Error ? error.message : "Could not start camera recording.");
    }
  };

  const handleRunDemo = async () => {
    setLoading(true);
    setErrorMessage("");
    try {
      const session = await createAndRunSyntheticSession();
      setSessionId(session.id);
      setHeadGlbUrl(`${API_BASE}/storage/runs/${session.id}/reconstructed.glb`);
      setAnchors(await getSessionAnchors(session.id));
      setAppearance(await getSessionAppearance(session.id));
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
      let profile = await getSessionAppearance(session.id);
      if (hairstyle !== "auto") {
        profile = await updateSessionHairstyle(session.id, hairstyle);
        setHeadGlbUrl(`${API_BASE}/storage/runs/${session.id}/reconstructed.glb?v=${Date.now()}`);
      }
      setAppearance(profile);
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

  const handleTargetChange = (nextTarget: "lobe" | "helix") => {
    setTarget(nextTarget);
    const targetAsset = jewelryAssets.find((asset) => asset.anchor_target === nextTarget);
    if (targetAsset) setSelectedAssetId(targetAsset.id);
  };

  const handleHairstyleChange = async (value: "auto" | "short" | "long") => {
    setHairstyle(value);
    if (!sessionId) return;
    setErrorMessage("");
    try {
      const profile = await updateSessionHairstyle(sessionId, value);
      setAppearance(profile);
      setHeadGlbUrl(`${API_BASE}/storage/runs/${sessionId}/reconstructed.glb?v=${Date.now()}`);
    } catch (error) {
      setErrorMessage(error instanceof Error ? error.message : "Could not update hairstyle.");
    }
  };

  const activeAnchor = anchors?.ears?.[earSide]?.targets?.[target] ?? null;
  const selectedAsset = jewelryAssets.find((asset) => asset.id === selectedAssetId) ?? null;
  const jewelryGlbUrl = selectedAsset
    ? new URL(selectedAsset.glb_url, `${API_BASE}/`).toString()
    : null;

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
          disabled={loading || recording || !uploadFile || !consent}
          style={{ padding: "10px 16px", borderRadius: 8 }}
        >
          {loading ? "Processing..." : "Upload & Reconstruct"}
        </button>
        <div style={{ flexBasis: "100%", borderTop: "1px solid #30363d", paddingTop: 12 }}>
          <p style={{ margin: "0 0 10px", fontSize: 13 }}>
            Or capture yourself live. Camera access stays in this browser until you upload.
          </p>
          <video
            ref={captureVideoRef}
            autoPlay
            muted
            playsInline
            aria-label="Live camera preview"
            style={{
              display: cameraActive ? "block" : "none",
              width: "min(100%, 480px)",
              maxHeight: 320,
              marginBottom: 10,
              borderRadius: 8,
              background: "#0b0d11",
              transform: "scaleX(-1)",
            }}
          />
          {!cameraActive ? (
            <button type="button" onClick={startCamera} disabled={loading}>
              Start live camera
            </button>
          ) : (
            <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
              <button type="button" onClick={capturePhoto} disabled={recording || loading}>
                Capture photo
              </button>
              {recording ? (
                <button
                  type="button"
                  onClick={() => recorderRef.current?.stop()}
                  disabled={loading}
                >
                  Stop recording ({recordingSeconds}s)
                </button>
              ) : (
                <button type="button" onClick={startRecording} disabled={loading}>
                  Record turntable video (max 60s)
                </button>
              )}
              <button
                type="button"
                onClick={stopCamera}
                disabled={recording || loading}
              >
                Turn camera off
              </button>
            </div>
          )}
        </div>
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
          jewelryGlbUrl={jewelryGlbUrl}
          anchor={activeAnchor}
          metalFinish={metalFinish}
          cameraPreset={cameraPreset}
          offsetMm={offsetMm}
          pickLandmarkMode={pickLandmarkMode}
          onPickPoint={handlePickPoint}
        />

        <aside style={{ background: "#161b22", padding: 16, borderRadius: 12, display: "flex", flexDirection: "column", gap: 14 }}>
          {appearance && (
            <section
              aria-label="Detected appearance profile"
              style={{ padding: 10, border: "1px solid #30363d", borderRadius: 8, fontSize: 12 }}
            >
              <strong>Detected Profile</strong>
              <div style={{ marginTop: 6 }}>Face Type: {appearance.face_type}</div>
              <div style={{ display: "flex", alignItems: "center", gap: 7, marginTop: 5 }}>
                Skin Tone:
                <span
                  aria-label={`Skin tone ${appearance.skin_hex}`}
                  style={{
                    width: 18,
                    height: 18,
                    borderRadius: "50%",
                    background: appearance.skin_hex,
                    border: "1px solid #94a3b8",
                  }}
                />
                {appearance.skin_hex}
              </div>
              <div style={{ marginTop: 5 }}>Detected Hair: {appearance.hair_length}</div>
            </section>
          )}

          <div>
            <label htmlFor="hairstyle" style={{ fontSize: 12, color: "#94a3b8" }}>
              Hairstyle
            </label>
            <select
              id="hairstyle"
              value={hairstyle}
              onChange={(event) => {
                const value = event.target.value;
                if (value === "auto" || value === "short" || value === "long") {
                  void handleHairstyleChange(value);
                }
              }}
              disabled={!sessionId || loading}
              style={{ width: "100%", marginTop: 6, padding: 6 }}
            >
              <option value="auto">Auto</option>
              <option value="short">Short Smart</option>
              <option value="long">Long Hair</option>
            </select>
          </div>

          <div>
            <label style={{ fontSize: 12, color: "#94a3b8" }}>Ear Side &amp; Target</label>
            <div style={{ display: "flex", gap: 8, marginTop: 6 }}>
              <button onClick={() => { setEarSide("left"); setCameraPreset("left_ear"); }}>Left Ear</button>
              <button onClick={() => { setEarSide("right"); setCameraPreset("right_ear"); }}>Right Ear</button>
            </div>
            <div style={{ display: "flex", gap: 8, marginTop: 6 }}>
              <button
                aria-pressed={target === "lobe"}
                onClick={() => handleTargetChange("lobe")}
              >
                Lobe
              </button>
              <button
                aria-pressed={target === "helix"}
                onClick={() => handleTargetChange("helix")}
              >
                Helix
              </button>
            </div>
          </div>

          <div>
            <label htmlFor="jewelry-asset" style={{ fontSize: 12, color: "#94a3b8" }}>
              Jewelry Design
            </label>
            <select
              id="jewelry-asset"
              value={selectedAsset?.id ?? ""}
              onChange={(event) => {
                const asset = jewelryAssets.find((candidate) => candidate.id === event.target.value);
                if (!asset) return;
                setSelectedAssetId(asset.id);
                setTarget(asset.anchor_target);
              }}
              disabled={jewelryAssets.length === 0}
              style={{ width: "100%", marginTop: 6, padding: 6 }}
            >
              {jewelryAssets.length === 0 ? (
                <option value="">No jewelry models available</option>
              ) : (
                jewelryAssets.map((asset) => (
                  <option key={asset.id} value={asset.id}>{asset.name}</option>
                ))
              )}
            </select>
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
