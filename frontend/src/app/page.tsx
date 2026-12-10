"use client";

import React, { useEffect, useRef, useState } from "react";
import TryOnCanvas, { CameraPreset, MetalFinish } from "@/components/TryOnCanvas";
import PhotoJewelryOverlay from "@/components/PhotoJewelryOverlay";
import JewelryThumbnail from "@/components/JewelryThumbnail";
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
import type { AnchorFrame } from "@/lib/api";
import type { PhotoProjection } from "@/components/TryOnCanvas";

type PhotoBounds = { left: number; top: number; width: number; height: number };

function unprojectPhotoAnchor(
  uv: [number, number],
  z: number,
  projection: PhotoProjection
): [number, number, number] | null {
  const a = projection[0][0];
  const b = projection[0][1];
  const c = projection[1][0];
  const d = projection[1][1];
  const determinant = a * d - b * c;
  if (!Number.isFinite(determinant) || Math.abs(determinant) < 1e-10) return null;

  const du = uv[0] - z * projection[2][0] - projection[3][0];
  const dv = uv[1] - z * projection[2][1] - projection[3][1];
  return [(du * d - c * dv) / determinant, (a * dv - b * du) / determinant, z];
}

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
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const captureStreamRef = useRef<MediaStream | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const recordingChunksRef = useRef<Blob[]>([]);
  const photoStageRef = useRef<HTMLDivElement | null>(null);
  const photoDragRef = useRef<{ pointerId: number; key: string; uv: [number, number] } | null>(null);
  const jewelryCarouselRef = useRef<HTMLDivElement | null>(null);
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
  const [cameraPreset, setCameraPreset] = useState<CameraPreset>("three_quarter");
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
  const [uploadPreviewUrl, setUploadPreviewUrl] = useState<string | null>(null);
  const [photoSize, setPhotoSize] = useState<{ width: number; height: number } | null>(null);
  const [photoBounds, setPhotoBounds] = useState<PhotoBounds | null>(null);
  const [comparisonPosition, setComparisonPosition] = useState(50);
  const [jewelrySize, setJewelrySize] = useState(1);
  const [photoAnchorOverride, setPhotoAnchorOverride] = useState<{ key: string; uv: [number, number] } | null>(null);
  const [modelExpanded, setModelExpanded] = useState(false);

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
    if (!uploadFile) {
      setUploadPreviewUrl(null);
      return;
    }
    const url = URL.createObjectURL(uploadFile);
    setUploadPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [uploadFile]);

  useEffect(() => {
    const stage = photoStageRef.current;
    if (!stage || !photoSize) {
      setPhotoBounds(null);
      return;
    }
    const updateBounds = () => {
      const { width, height } = stage.getBoundingClientRect();
      if (!width || !height) return;
      const scale = Math.min(width / photoSize.width, height / photoSize.height);
      const displayWidth = photoSize.width * scale;
      const displayHeight = photoSize.height * scale;
      setPhotoBounds({
        left: (width - displayWidth) / 2,
        top: (height - displayHeight) / 2,
        width: displayWidth,
        height: displayHeight,
      });
    };
    const observer = new ResizeObserver(updateBounds);
    observer.observe(stage);
    updateBounds();
    return () => observer.disconnect();
  }, [photoSize]);

  useEffect(() => {
    let active = true;
    getJewelryAssets()
      .then((assets) => {
        if (!active) return;
        setJewelryAssets(assets);
        const defaultAsset = assets.find((asset) => asset.name === "Royal Jhumka")
          ?? assets.find((asset) => asset.anchor_target === "lobe")
          ?? assets[0];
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

  const setSourceMedia = (file: File | null) => {
    setUploadFile(file);
    setSessionId(null);
    setHeadGlbUrl(null);
    setAnchors(null);
    setAppearance(null);
    setPhotoSize(null);
    setPickLandmarkMode(false);
    setPhotoAnchorOverride(null);
    photoDragRef.current = null;
  };

  const applyAppearanceProfile = (profile: AppearanceProfile) => {
    setAppearance(profile);
    if (profile.visible_ear === "left" || profile.visible_ear === "right") {
      setEarSide(profile.visible_ear);
      setCameraPreset(profile.visible_ear === "left" ? "left_ear" : "right_ear");
    } else {
      setCameraPreset("three_quarter");
    }
  };

  const selectEar = (side: "left" | "right") => {
    setEarSide(side);
    setCameraPreset(side === "left" ? "left_ear" : "right_ear");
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
      setSourceMedia(file);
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
        setSourceMedia(videoFile);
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
      setSourceMedia(null);
      const session = await createAndRunSyntheticSession();
      setSessionId(session.id);
      setPickLandmarkMode(false);
      setHeadGlbUrl(`${API_BASE}/storage/runs/${session.id}/reconstructed.glb`);
      setAnchors(await getSessionAnchors(session.id));
      applyAppearanceProfile(await getSessionAppearance(session.id));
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
      setPickLandmarkMode(false);
      setHeadGlbUrl(`${API_BASE}/storage/runs/${session.id}/reconstructed.glb`);
      setAnchors(await getSessionAnchors(session.id));
      let profile = await getSessionAppearance(session.id);
      if (hairstyle !== "auto") {
        profile = await updateSessionHairstyle(session.id, hairstyle);
        setHeadGlbUrl(`${API_BASE}/storage/runs/${session.id}/reconstructed.glb?v=${Date.now()}`);
      }
      applyAppearanceProfile(profile);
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
    try {
      const res = await fetch(`${API_BASE}/api/v1/sessions/${sessionId}/anchors`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          [earSide]: {
            [landmarkKey]: { position_xyz: xyz },
          },
        }),
      });
      if (!res.ok) {
        const body = await res.json().catch(() => null);
        throw new Error(body?.detail || `Could not update the anchor (${res.status}).`);
      }
      setAnchors(await res.json());
      setPickLandmarkMode(false);
    } catch (error) {
      setErrorMessage(error instanceof Error ? error.message : "Could not update the ear anchor.");
    }
  };

  const photoUvFromPointer = (
    event: React.PointerEvent<HTMLDivElement>,
    clampToImage: boolean
  ): [number, number] | null => {
    if (!photoBounds || !photoStageRef.current) return null;
    const stage = photoStageRef.current;
    const bounds = stage.getBoundingClientRect();
    const imageX = event.clientX - bounds.left - photoBounds.left;
    const imageY = event.clientY - bounds.top - photoBounds.top;
    if (!clampToImage && (imageX < 0 || imageY < 0 || imageX > photoBounds.width || imageY > photoBounds.height)) {
      return null;
    }
    return [
      Math.min(0.99, Math.max(0.01, imageX / photoBounds.width)),
      Math.min(0.99, Math.max(0.01, imageY / photoBounds.height)),
    ];
  };

  const handlePhotoPointerDown = (event: React.PointerEvent<HTMLDivElement>) => {
    if (!photoUrl || !activeAnchor || event.button !== 0) return;
    if (event.target instanceof Element && event.target.closest("[data-photo-placement-block]")) return;
    const uv = photoUvFromPointer(event, false);
    if (!uv) return;
    const key = `${earSide}:${target}`;
    photoDragRef.current = { pointerId: event.pointerId, key, uv };
    event.currentTarget.setPointerCapture(event.pointerId);
    setPhotoAnchorOverride({ key, uv });
    setErrorMessage("");
  };

  const handlePhotoPointerMove = (event: React.PointerEvent<HTMLDivElement>) => {
    const drag = photoDragRef.current;
    if (!drag || drag.pointerId !== event.pointerId) return;
    const uv = photoUvFromPointer(event, true);
    if (!uv) return;
    drag.uv = uv;
    setPhotoAnchorOverride({ key: drag.key, uv });
  };

  const handlePhotoPointerUp = (event: React.PointerEvent<HTMLDivElement>) => {
    const drag = photoDragRef.current;
    if (!drag || drag.pointerId !== event.pointerId) return;
    const uv = photoUvFromPointer(event, true) ?? drag.uv;
    photoDragRef.current = null;
    setPhotoAnchorOverride({ key: drag.key, uv });
    if (!appearance?.photo_projection || !activeAnchor) return;
    const xyz = unprojectPhotoAnchor(uv, activeAnchor.position_xyz[2], appearance.photo_projection);
    if (!xyz) {
      setErrorMessage("Photo anchor moved locally, but its 3D projection is not stable enough to save.");
      return;
    }
    void handlePickPoint(xyz);
  };

  const updateComparisonFromPointer = (clientX: number) => {
    const stage = photoStageRef.current;
    if (!stage) return;
    const bounds = stage.getBoundingClientRect();
    const percentage = ((clientX - bounds.left) / bounds.width) * 100;
    setComparisonPosition(Math.min(100, Math.max(0, percentage)));
  };

  const handleDividerPointerDown = (event: React.PointerEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.stopPropagation();
    event.currentTarget.setPointerCapture(event.pointerId);
    updateComparisonFromPointer(event.clientX);
  };

  const handleDividerPointerMove = (event: React.PointerEvent<HTMLDivElement>) => {
    event.stopPropagation();
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      updateComparisonFromPointer(event.clientX);
    }
  };

  const handleDividerPointerUp = (event: React.PointerEvent<HTMLDivElement>) => {
    event.stopPropagation();
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
  };

  const handleDividerKeyDown = (event: React.KeyboardEvent<HTMLDivElement>) => {
    if (event.key === "ArrowLeft" || event.key === "ArrowDown") {
      event.preventDefault();
      setComparisonPosition((value) => Math.max(0, value - 2));
    } else if (event.key === "ArrowRight" || event.key === "ArrowUp") {
      event.preventDefault();
      setComparisonPosition((value) => Math.min(100, value + 2));
    } else if (event.key === "Home") {
      event.preventDefault();
      setComparisonPosition(0);
    } else if (event.key === "End") {
      event.preventDefault();
      setComparisonPosition(100);
    }
  };

  const scrollCarousel = (direction: -1 | 1) => {
    jewelryCarouselRef.current?.scrollBy({
      left: direction * 260,
      behavior: "smooth",
    });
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
      applyAppearanceProfile(profile);
      setHeadGlbUrl(`${API_BASE}/storage/runs/${sessionId}/reconstructed.glb?v=${Date.now()}`);
    } catch (error) {
      setErrorMessage(error instanceof Error ? error.message : "Could not update hairstyle.");
    }
  };

  const activeAnchor = anchors?.ears?.[earSide]?.targets?.[target] ?? null;
  const photoAnchorKey = `${earSide}:${target}`;
  const photoAnchor = photoAnchorOverride?.key === photoAnchorKey
    ? photoAnchorOverride.uv
    : anchors?.photo_anchors_2d?.[earSide]?.[target]
      ?? appearance?.photo_anchors_2d?.[earSide]?.[target]
      ?? null;
  const selectedAsset = jewelryAssets.find((asset) => asset.id === selectedAssetId) ?? null;
  const orderedJewelryAssets = [...jewelryAssets].sort((a, b) => {
    const order = ["Royal Jhumka", "Classic Huggie Hoop", "Solitaire Halo Stud", "Sculpted Helix Cuff"];
    return order.indexOf(a.name) - order.indexOf(b.name);
  });
  const jewelryGlbUrl = selectedAsset
    ? new URL(selectedAsset.glb_url, `${API_BASE}/`).toString()
    : null;
  const overlayHeightRatio = selectedAsset?.category === "jhumka" || selectedAsset?.category === "hoop"
    ? 54 / 220
    : 26 / 220;
  const photoUrl = uploadFile?.type.startsWith("image/") && uploadPreviewUrl
    ? uploadPreviewUrl
    : appearance?.reference_image_name && sessionId
      ? `${API_BASE}/storage/runs/${sessionId}/selected_views/${encodeURIComponent(appearance.reference_image_name)}`
      : null;

  const controlButton: React.CSSProperties = {
    border: "1px solid #343943",
    borderRadius: 9,
    background: "#1a1e26",
    color: "#f1f5f9",
    padding: "9px 13px",
    cursor: "pointer",
  };
  const photoModelCard: React.CSSProperties = modelExpanded
    ? {
        position: "fixed",
        inset: 16,
        zIndex: 1000,
        background: "#11141a",
        padding: 12,
        border: "1px solid #454b56",
        borderRadius: 16,
        display: "flex",
        flexDirection: "column",
      }
    : {
        position: "absolute",
        right: 14,
        bottom: 14,
        zIndex: 5,
        width: 220,
        height: 260,
        boxSizing: "border-box",
        background: "rgba(17, 20, 26, 0.94)",
        padding: 10,
        border: "1px solid rgba(255,255,255,.2)",
        borderRadius: 14,
        boxShadow: "0 12px 36px rgba(0,0,0,.4)",
      };

  return (
    <main style={{ maxWidth: 1440, margin: "0 auto", padding: "24px clamp(14px, 3vw, 36px)", color: "#f1f5f9" }}>
      <header style={{ display: "flex", flexWrap: "wrap", justifyContent: "space-between", alignItems: "center", gap: 12, marginBottom: 18, padding: "12px 14px", border: "1px solid #2d323d", borderRadius: 16, background: "#151820" }}>
        <div>
          <h1 style={{ margin: 0, fontSize: 22 }}>JewelFit</h1>
          <p style={{ margin: "4px 0 0", color: "#c5a35b", fontSize: 12, letterSpacing: ".08em" }}>
            Try • Explore • Choose
          </p>
        </div>
        <input
          ref={fileInputRef}
          type="file"
          accept="image/jpeg,image/png,image/webp,video/mp4,video/quicktime,video/x-msvideo,video/x-matroska,video/webm"
          onChange={(event) => {
            setSourceMedia(event.target.files?.[0] ?? null);
            setErrorMessage("");
          }}
          style={{ display: "none" }}
        />
        <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 7 }}>
          <button type="button" onClick={() => fileInputRef.current?.click()} style={{ ...controlButton, background: "#f5c96b", color: "#171717", fontWeight: 700 }}>
            Upload Photo
          </button>
          <button type="button" onClick={() => cameraActive ? stopCamera() : void startCamera()} disabled={loading || recording} style={controlButton}>
            {cameraActive ? "Stop Camera" : "Live Camera"}
          </button>
          <button type="button" onClick={handleRunDemo} disabled={loading} style={{ ...controlButton, padding: "8px 10px", color: "#cbd5e1" }}>
            {loading ? "Working…" : "Demo"}
          </button>
          <span aria-label="Ear selection" style={{ display: "flex", gap: 4 }}>
            {(["left", "right"] as const).map((side) => (
              <button
                key={side}
                type="button"
                aria-pressed={earSide === side}
                onClick={() => selectEar(side)}
                style={{
                  ...controlButton,
                  padding: "8px 10px",
                  borderColor: earSide === side ? "#f5c96b" : "#343943",
                  textTransform: "capitalize",
                }}
              >
                {side} Ear
              </button>
            ))}
          </span>
          <span aria-label="Metal finish" style={{ display: "flex", gap: 4 }}>
            {([
              ["yellow_gold", "18k Yellow Gold"],
              ["white_gold", "White Gold"],
              ["rose_gold", "18k Rose Gold"],
            ] as const).map(([finish, label]) => (
              <button
                key={finish}
                type="button"
                aria-pressed={metalFinish === finish}
                onClick={() => setMetalFinish(finish)}
                style={{
                  ...controlButton,
                  padding: "8px 9px",
                  fontSize: 11,
                  whiteSpace: "nowrap",
                  borderColor: metalFinish === finish ? "#f5c96b" : "#343943",
                }}
              >
                {label}
              </button>
            ))}
          </span>
        </div>
      </header>

      <section
        aria-label="Before and after jewelry try-on"
        style={{ position: "relative", marginBottom: 18 }}
      >
        <div
          ref={photoStageRef}
          onPointerDown={handlePhotoPointerDown}
          onPointerMove={handlePhotoPointerMove}
          onPointerUp={handlePhotoPointerUp}
          onPointerCancel={handlePhotoPointerUp}
          style={{
            position: "relative",
            width: "100%",
            height: "min(58vh, 620px)",
            minHeight: 360,
            overflow: "hidden",
            borderRadius: 16,
            border: "1px solid #2d323d",
            background: "radial-gradient(ellipse at 50% 42%, #262932 0%, #11141a 72%)",
            cursor: photoUrl && activeAnchor ? "crosshair" : "default",
            touchAction: photoUrl && activeAnchor ? "none" : "auto",
          }}
        >
          {photoUrl && (
            <img
              src={photoUrl}
              alt="Original face photo for virtual jewelry try-on"
              onLoad={(event) => setPhotoSize({
                width: event.currentTarget.naturalWidth,
                height: event.currentTarget.naturalHeight,
              })}
              style={{ position: "absolute", inset: 0, width: "100%", height: "100%", objectFit: "contain" }}
            />
          )}
          {!photoUrl && (
            <div style={{ position: "absolute", inset: 0, display: "grid", placeItems: "center", color: "#9aa4b2", textAlign: "center", padding: 24 }}>
              <div>
                <strong style={{ display: "block", color: "#e5e7eb", marginBottom: 8 }}>Your photo becomes the try-on stage</strong>
                Upload a face photo or capture one live, then reconstruct to place jewelry on your image.
              </div>
            </div>
          )}
          {photoUrl && photoBounds && activeAnchor && photoAnchor && (
            <div
              aria-label="After view with jewelry"
              style={{
                position: "absolute",
                inset: 0,
                clipPath: `inset(0 0 0 ${comparisonPosition}%)`,
                pointerEvents: "none",
              }}
            >
              <div style={{ position: "absolute", left: photoBounds.left, top: photoBounds.top, width: photoBounds.width, height: photoBounds.height }}>
                <PhotoJewelryOverlay
                  jewelryGlbUrl={jewelryGlbUrl}
                  photoAnchor={photoAnchor}
                  faceWidthNorm={appearance?.face_width_norm ?? null}
                  headPose={appearance?.head_pose}
                  metalFinish={metalFinish}
                  sizeScale={jewelrySize}
                  heightRatio={overlayHeightRatio}
                  onError={setErrorMessage}
                />
              </div>
            </div>
          )}
          {photoUrl && (
            <>
              <span style={{ position: "absolute", left: 16, top: 16, zIndex: 3, padding: "7px 12px", borderRadius: 20, background: "rgba(7,9,12,.78)", border: "1px solid rgba(255,255,255,.2)", fontSize: 12, fontWeight: 700, pointerEvents: "none" }}>BEFORE</span>
              <span style={{ position: "absolute", right: 16, top: 16, zIndex: 3, padding: "7px 12px", borderRadius: 20, background: "rgba(245,201,107,.94)", color: "#171717", fontSize: 12, fontWeight: 700, pointerEvents: "none" }}>AFTER</span>
              <div
                aria-hidden="true"
                style={{
                  position: "absolute",
                  top: 0,
                  bottom: 0,
                  left: `${comparisonPosition}%`,
                  zIndex: 4,
                  width: 2,
                  background: "#fff",
                  boxShadow: "0 0 10px rgba(0,0,0,.65)",
                  pointerEvents: "none",
                }}
              />
              <div
                role="slider"
                aria-label="Before and after comparison"
                aria-valuemin={0}
                aria-valuemax={100}
                aria-valuenow={Math.round(comparisonPosition)}
                tabIndex={0}
                onPointerDown={handleDividerPointerDown}
                onPointerMove={handleDividerPointerMove}
                onPointerUp={handleDividerPointerUp}
                onPointerCancel={handleDividerPointerUp}
                onKeyDown={handleDividerKeyDown}
                style={{
                  position: "absolute",
                  left: `${comparisonPosition}%`,
                  top: "50%",
                  zIndex: 6,
                  width: 42,
                  height: 42,
                  transform: "translate(-50%, -50%)",
                  display: "grid",
                  placeItems: "center",
                  borderRadius: "50%",
                  border: "2px solid #fff",
                  background: "rgba(17,20,26,.88)",
                  color: "#fff",
                  boxShadow: "0 3px 14px rgba(0,0,0,.42)",
                  cursor: "ew-resize",
                  touchAction: "none",
                  userSelect: "none",
                  fontSize: 17,
                  fontWeight: 700,
                }}
              >
                ‹ ›
              </div>
            </>
          )}
        </div>

        {headGlbUrl && (
          <section
            aria-label="3D Model picture in picture"
            data-photo-placement-block
            style={photoModelCard}
          >
            <header style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, padding: "2px 2px 8px" }}>
              <strong style={{ fontSize: 13 }}>3D Model</strong>
              <div style={{ display: "flex", gap: 6 }}>
                <button type="button" onClick={() => setPickLandmarkMode((value) => !value)} style={{ ...controlButton, padding: "5px 8px", fontSize: 11 }}>
                  {pickLandmarkMode ? "Cancel 3D pick" : "3D Anchor"}
                </button>
                <button type="button" onClick={() => setModelExpanded((value) => !value)} aria-label={modelExpanded ? "Exit fullscreen 3D model" : "Expand 3D model"} style={{ ...controlButton, padding: "5px 9px" }}>
                  {modelExpanded ? "×" : "⛶"}
                </button>
              </div>
            </header>
            <div style={{ flex: modelExpanded ? 1 : undefined, minHeight: 0, height: modelExpanded ? undefined : 200 }}>
              <TryOnCanvas
                key="model-preview"
                viewMode="model"
                canvasHeight={modelExpanded ? "calc(100vh - 92px)" : "200px"}
                headGlbUrl={headGlbUrl}
                jewelryGlbUrl={jewelryGlbUrl}
                anchor={activeAnchor}
                metalFinish={metalFinish}
                cameraPreset={cameraPreset}
                earSide={earSide}
                anchorTarget={target}
                offsetMm={offsetMm}
                pickLandmarkMode={pickLandmarkMode}
                onPickPoint={handlePickPoint}
                onError={setErrorMessage}
              />
            </div>
          </section>
        )}
      </section>

      {photoUrl && <p style={{ margin: "-8px 4px 12px", color: "#aab2bf", fontSize: 12 }}>Click or drag on the photo to place the jewelry; drag the center handle to compare.</p>}

      <section
        aria-label="Jewelry Carousel"
        style={{
          position: "relative",
          zIndex: 1,
          display: "flex",
          alignItems: "center",
          gap: 8,
          padding: "10px 12px",
          margin: "0 0 16px",
          border: "1px solid #383d47",
          borderRadius: 16,
          background: "rgba(17,20,26,.96)",
          boxShadow: "0 -8px 30px rgba(0,0,0,.3)",
          backdropFilter: "blur(14px)",
        }}
      >
        <button type="button" aria-label="Previous jewelry designs" onClick={() => scrollCarousel(-1)} style={{ ...controlButton, padding: "9px 12px", fontSize: 18 }}>‹</button>
        <div ref={jewelryCarouselRef} style={{ display: "flex", flex: 1, minWidth: 0, gap: 9, overflowX: "auto", scrollBehavior: "smooth", scrollbarWidth: "thin" }}>
          {orderedJewelryAssets.map((asset) => {
            const selected = asset.id === selectedAssetId;
            const thumbnailUrl = new URL(asset.glb_url, `${API_BASE}/`).toString();
            return (
              <button
                key={asset.id}
                type="button"
                aria-pressed={selected}
                onClick={() => {
                  setSelectedAssetId(asset.id);
                  setTarget(asset.anchor_target);
                }}
                style={{
                  ...controlButton,
                  flex: "0 0 142px",
                  padding: "6px 8px",
                  borderColor: selected ? "#f5c96b" : "#343943",
                  background: selected ? "#29251b" : "#191d25",
                  textAlign: "left",
                }}
              >
                <span style={{ display: "grid", placeItems: "center", height: 74, marginBottom: 4, overflow: "hidden", borderRadius: 8, background: "radial-gradient(ellipse at 50% 40%, #363a42, #191c22)" }}>
                  <JewelryThumbnail url={thumbnailUrl} finish={metalFinish} name={asset.name} />
                </span>
                <span style={{ display: "block", fontSize: 11, fontWeight: 700, whiteSpace: "nowrap" }}>{asset.name}</span>
                <span style={{ display: "block", marginTop: 2, color: "#9aa4b2", fontSize: 9 }}>{asset.anchor_target === "helix" ? "Helix cuff" : "Lobe jewelry"}</span>
              </button>
            );
          })}
          {jewelryAssets.length === 0 && <span style={{ color: "#9aa4b2", fontSize: 13 }}>Loading jewelry designs…</span>}
        </div>
        <button type="button" aria-label="Next jewelry designs" onClick={() => scrollCarousel(1)} style={{ ...controlButton, padding: "9px 12px", fontSize: 18 }}>›</button>
        <label style={{ display: "grid", gap: 4, minWidth: 110, color: "#cbd5e1", fontSize: 10 }}>
          Size
          <input
            aria-label="Jewelry size"
            type="range"
            min={0.65}
            max={1.6}
            step={0.05}
            value={jewelrySize}
            onChange={(event) => setJewelrySize(Number(event.target.value))}
            style={{ accentColor: "#f5c96b" }}
          />
        </label>
      </section>

      <section aria-label="Upload or capture a face photo" style={{ padding: 14, marginBottom: 16, border: "1px solid #2d323d", borderRadius: 14, background: "#151820" }}>
        <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 12 }}>
          <div style={{ flex: "1 1 300px", fontSize: 13 }}>
            <span style={{ display: "block", marginBottom: 6, color: "#cbd5e1" }}>Photo or turntable video (max 250 MB)</span>
            <span style={{ color: "#9aa4b2", fontSize: 12 }}>{uploadFile?.name ?? "No media selected"}</span>
            <button type="button" onClick={() => fileInputRef.current?.click()} style={{ ...controlButton, display: "block", marginTop: 8, padding: "7px 10px", fontSize: 12 }}>Choose media</button>
          </div>
          <label style={{ flex: "1 1 300px", fontSize: 12, color: "#cbd5e1" }}>
            <input type="checkbox" checked={consent} onChange={(event) => setConsent(event.target.checked)} style={{ marginRight: 8 }} />
            I consent to local processing; media stays on this machine.
          </label>
          <button type="button" onClick={handleUpload} disabled={loading || recording || !uploadFile || !consent} style={controlButton}>
            {loading ? "Processing..." : "Upload & Reconstruct"}
          </button>
        </div>
        <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 10, marginTop: 12, paddingTop: 12, borderTop: "1px solid #2d323d" }}>
          <span style={{ flexBasis: "100%", fontSize: 12, color: "#9aa4b2" }}>Or capture yourself live. Camera access stays in this browser until you upload.</span>
          <video
            ref={captureVideoRef}
            autoPlay
            muted
            playsInline
            aria-label="Live camera preview"
            style={{ display: cameraActive ? "block" : "none", width: "min(100%, 360px)", maxHeight: 220, borderRadius: 9, background: "#0b0d11", transform: "scaleX(-1)" }}
          />
          {!cameraActive ? (
            <button type="button" onClick={startCamera} disabled={loading} style={controlButton}>Start live camera</button>
          ) : (
            <>
              <button type="button" onClick={capturePhoto} disabled={recording || loading} style={controlButton}>Capture photo</button>
              {recording ? (
                <button type="button" onClick={() => recorderRef.current?.stop()} disabled={loading} style={controlButton}>Stop recording ({recordingSeconds}s)</button>
              ) : (
                <button type="button" onClick={startRecording} disabled={loading} style={controlButton}>Record turntable video (max 60s)</button>
              )}
              <button type="button" onClick={stopCamera} disabled={recording || loading} style={controlButton}>Turn camera off</button>
            </>
          )}
        </div>
        {jobStatus && <p role="status" style={{ margin: "10px 0 0", fontSize: 13, color: "#cbd5e1" }}>{jobStatus}</p>}
        {errorMessage && <p role="alert" style={{ margin: "10px 0 0", color: "#fca5a5", fontSize: 13 }}>{errorMessage}</p>}
      </section>

      <section aria-label="Try-on controls" style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 12, padding: 12, marginBottom: 14, borderRadius: 14, background: "#151820", border: "1px solid #2d323d" }}>
        {appearance && (
          <div aria-label="Detected appearance profile" style={{ display: "flex", alignItems: "center", flexWrap: "wrap", gap: 10, padding: "7px 10px", borderRadius: 10, background: "#20242c", fontSize: 12 }}>
            <strong>Profile</strong>
            <span>Face: {appearance.face_type}</span>
            <span>Visible ear: {appearance.visible_ear ?? "both"}</span>
            <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
              Skin <span aria-label={`Skin tone ${appearance.skin_hex}`} style={{ width: 15, height: 15, borderRadius: "50%", background: appearance.skin_hex, border: "1px solid #cbd5e1" }} />
              {appearance.skin_hex}
            </span>
            <span>Hair: {appearance.hair_length === "long" ? "Long" : "Short"}</span>
          </div>
        )}
        <label htmlFor="hairstyle" style={{ fontSize: 12, color: "#aab2bf" }}>Hairstyle</label>
        <select
          id="hairstyle"
          value={hairstyle}
          onChange={(event) => {
            const value = event.target.value;
            if (value === "auto" || value === "short" || value === "long") void handleHairstyleChange(value);
          }}
          disabled={!sessionId || loading}
          style={{ ...controlButton, padding: "8px 10px" }}
        >
          <option value="auto">Auto</option>
          <option value="short">Short Smart</option>
          <option value="long">Long Hair</option>
        </select>
      </section>
    </main>
  );
}
