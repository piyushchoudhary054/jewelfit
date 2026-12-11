"use client";

import React, { useEffect, useRef, useState } from "react";
import TryOnCanvas, { CameraPreset, MetalFinish } from "@/components/TryOnCanvas";
import JewelryThumbnail from "@/components/JewelryThumbnail";
import {
  API_BASE,
  AttachmentTarget,
  AppearanceProfile,
  createAndRunSyntheticSession,
  deleteSessionAnnotation,
  EarAnchorsResponse,
  EarAnnotationTarget,
  FULL_GUIDED_VIEW_NAMES,
  GuidedView,
  getJewelryAssets,
  getReconstructionJob,
  getSessionAppearance,
  getSessionAnchors,
  getSavedAvatarAnchors,
  getSavedAvatars,
  JewelryAsset,
  ReconstructionJob,
  renderPhotorealisticTryOn,
  SavedAvatar,
  updateSessionHairstyle,
  uploadScan,
} from "@/lib/api";
import type { AnchorFrame } from "@/lib/api";

const GUIDED_VIEW_LABELS: Record<GuidedView, string> = {
  front: "Front",
  left_45: "Left 45°",
  right_45: "Right 45°",
  left_profile: "Left profile",
  right_profile: "Right profile",
  left_ear_closeup: "Left ear close-up",
  right_ear_closeup: "Right ear close-up",
  nose_closeup: "Nose close-up",
  neck_upper_chest: "Neck + upper chest",
};
const GUIDED_VIEW_YAW: Record<GuidedView, number> = {
  front: 0,
  left_45: -45,
  right_45: 45,
  left_profile: -90,
  right_profile: 90,
  left_ear_closeup: -90,
  right_ear_closeup: 90,
  nose_closeup: 0,
  neck_upper_chest: 0,
};

type StudioMode = "after" | "before_after" | "3d_fit";

function tryOnSlotForTarget(
  target: AttachmentTarget,
  earSide: "left" | "right",
): "left_ear" | "right_ear" | "nose_pin" | "nose_ring" | "neck_chain" {
  if (target === "lobe" || target === "helix") {
    return earSide === "left" ? "left_ear" : "right_ear";
  }
  if (target === "nose_septum") return "nose_ring";
  if (target.startsWith("nose_")) return "nose_pin";
  return "neck_chain";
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
  const recordingStartedAtRef = useRef<number | null>(null);
  const jewelryCarouselRef = useRef<HTMLDivElement | null>(null);
  const comparisonStageRef = useRef<HTMLDivElement | null>(null);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [headGlbUrl, setHeadGlbUrl] = useState<string | null>(null);
  const [anchors, setAnchors] = useState<EarAnchorsResponse | null>(null);
  const [earSide, setEarSide] = useState<"left" | "right">("left");
  const [target, setTarget] = useState<AttachmentTarget>("lobe");
  const [jewelryAssets, setJewelryAssets] = useState<JewelryAsset[]>([]);
  const [selectedAssetId, setSelectedAssetId] = useState("");
  const [appearance, setAppearance] = useState<AppearanceProfile | null>(null);
  const [hairstyle, setHairstyle] = useState<"auto" | "short" | "long">("auto");
  const [metalFinish, setMetalFinish] = useState<MetalFinish>("yellow_gold");
  const [cameraPreset, setCameraPreset] = useState<CameraPreset>("three_quarter");
  const [offsetMm, setOffsetMm] = useState<[number, number, number]>([0, 0, 0]);
  const [pickLandmarkMode, setPickLandmarkMode] = useState(false);
  const [earAnnotationTarget, setEarAnnotationTarget] =
    useState<EarAnnotationTarget>("lobe_tip");
  const [showWireframe, setShowWireframe] = useState(false);
  const [showLandmarks, setShowLandmarks] = useState(false);
  const [showAnchors, setShowAnchors] = useState(false);
  const [showJewelry, setShowJewelry] = useState(true);
  const [loading, setLoading] = useState(false);
  const [uploadFiles, setUploadFiles] = useState<File[]>([]);
  const [capturedViews, setCapturedViews] = useState<Partial<Record<GuidedView, File>>>({});
  const [activeGuidedView, setActiveGuidedView] = useState<GuidedView>("front");
  const [consent, setConsent] = useState(false);
  const [cloudConsent, setCloudConsent] = useState(false);
  const [studioMode, setStudioMode] = useState<StudioMode>("before_after");
  const [tryOnImageUrl, setTryOnImageUrl] = useState<string | null>(null);
  const [studioBeforeUrl, setStudioBeforeUrl] = useState<string | null>(null);
  const [tryOnStatus, setTryOnStatus] = useState("");
  const [bodyTemplate, setBodyTemplate] = useState<"male" | "female">("male");
  const [jewelryFilter, setJewelryFilter] = useState<"all" | "male" | "female">("all");
  const [comparisonPosition, setComparisonPosition] = useState(50);
  const [comparisonDragging, setComparisonDragging] = useState(false);
  const [maskCenterUv, setMaskCenterUv] = useState<[number, number] | null>(null);
  const [placementDragging, setPlacementDragging] = useState(false);
  const [jobStatus, setJobStatus] = useState("");
  const [errorMessage, setErrorMessage] = useState("");
  const [cameraActive, setCameraActive] = useState(false);
  const [recording, setRecording] = useState(false);
  const [recordingSeconds, setRecordingSeconds] = useState(0);
  const [liveQuality, setLiveQuality] = useState<{
    initialized: boolean;
    luma: number;
    sharpness: number;
  }>({ initialized: false, luma: 0, sharpness: 0 });
  const [uploadPreviewUrl, setUploadPreviewUrl] = useState<string | null>(null);
  const [jewelrySize, setJewelrySize] = useState(1);
  const [modelExpanded, setModelExpanded] = useState(false);
  const [savedAvatars, setSavedAvatars] = useState<SavedAvatar[]>([]);
  const photoImageRef = useRef<HTMLImageElement | null>(null);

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
    getSavedAvatars()
      .then((avatars) => {
        if (active) setSavedAvatars(avatars);
      })
      .catch((error: unknown) => {
        if (active) {
          setErrorMessage(error instanceof Error ? error.message : "Could not load saved avatars.");
        }
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    const previewFile = uploadFiles.find((file) => file.type.startsWith("image/"));
    if (!previewFile) {
      setUploadPreviewUrl(null);
      return;
    }
    const url = URL.createObjectURL(previewFile);
    setUploadPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [uploadFiles]);

  useEffect(() => {
    if (!cameraActive) {
      setLiveQuality({ initialized: false, luma: 0, sharpness: 0 });
      return;
    }

    const video = captureVideoRef.current;
    const canvas = document.createElement("canvas");
    canvas.width = 160;
    canvas.height = 120;
    const context = canvas.getContext("2d", { willReadFrequently: true });
    if (!video || !context) return;

    const sampleQuality = () => {
      if (video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA || !video.videoWidth) return;
      context.drawImage(video, 0, 0, canvas.width, canvas.height);
      const { data } = context.getImageData(0, 0, canvas.width, canvas.height);
      let lumaTotal = 0;
      const gray = new Float32Array(canvas.width * canvas.height);
      for (let pixel = 0; pixel < gray.length; pixel += 1) {
        const index = pixel * 4;
        const luma = 0.299 * data[index] + 0.587 * data[index + 1] + 0.114 * data[index + 2];
        gray[pixel] = luma;
        lumaTotal += luma;
      }

      let laplacianTotal = 0;
      let laplacianSquaredTotal = 0;
      let samples = 0;
      for (let y = 1; y < canvas.height - 1; y += 1) {
        for (let x = 1; x < canvas.width - 1; x += 1) {
          const index = y * canvas.width + x;
          const laplacian = gray[index - canvas.width] + gray[index - 1]
            + gray[index + 1] + gray[index + canvas.width] - 4 * gray[index];
          laplacianTotal += laplacian;
          laplacianSquaredTotal += laplacian * laplacian;
          samples += 1;
        }
      }
      const luma = lumaTotal / gray.length;
      const meanLaplacian = laplacianTotal / samples;
      const sharpness = laplacianSquaredTotal / samples - meanLaplacian * meanLaplacian;
      setLiveQuality({ initialized: true, luma, sharpness });
    };

    const timer = window.setInterval(sampleQuality, 700);
    sampleQuality();
    return () => window.clearInterval(timer);
  }, [cameraActive]);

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
    if (recordingSeconds >= 8 && recorderRef.current?.state === "recording") {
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

  const setSourceMedia = (media: File | File[] | null, preserveGuidedViews = false) => {
    const files = media ? (Array.isArray(media) ? media : [media]) : [];
    setUploadFiles(files);
    if (!preserveGuidedViews) setCapturedViews({});
    setSessionId(null);
    setHeadGlbUrl(null);
    setAnchors(null);
    setAppearance(null);
    setTryOnImageUrl(null);
    setStudioBeforeUrl(null);
    setTryOnStatus("");
    setMaskCenterUv(null);
    setStudioMode("before_after");
    setPickLandmarkMode(false);
  };

  const applyAppearanceProfile = (profile: AppearanceProfile) => {
    setAppearance(profile);
    setBodyTemplate(profile.body_template ?? "male");
    if (profile.visible_ear === "left" || profile.visible_ear === "right") {
      setEarSide(profile.visible_ear);
      setCameraPreset(profile.visible_ear === "left" ? "left_ear" : "right_ear");
    } else {
      setCameraPreset("three_quarter");
    }
  };

  const handleBodyTemplateChange = (value: "male" | "female") => {
    setBodyTemplate(value);
    setJewelryFilter(value);
    setAppearance((current) =>
      current
        ? {
            ...current,
            body_template: value,
            body_template_manual: true,
          }
        : current,
    );
    setTryOnImageUrl(null);
    setStudioBeforeUrl(null);
    setTryOnStatus(
      `${value === "male" ? "Male" : "Female"} body template selected. Render to update the studio portrait.`,
    );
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

  const captureGuidedView = () => {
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
      setErrorMessage("Could not prepare the guided-view photo.");
      return;
    }

    context.drawImage(video, 0, 0, canvas.width, canvas.height);
    canvas.toBlob((blob) => {
      if (!blob) {
        setErrorMessage("Could not encode the guided-view photo.");
        return;
      }
      const file = new File([blob], `jewelfit_${activeGuidedView}_${Date.now()}.jpg`, {
        type: "image/jpeg",
      });
      const nextViews = { ...capturedViews, [activeGuidedView]: file };
      setCapturedViews(nextViews);
      const orderedFiles = FULL_GUIDED_VIEW_NAMES
        .map((view) => nextViews[view])
        .filter((viewFile): viewFile is File => Boolean(viewFile));
      setSourceMedia(orderedFiles, true);
      const nextView = FULL_GUIDED_VIEW_NAMES
        .find((view) => !nextViews[view]);
      if (nextView) setActiveGuidedView(nextView);
      setErrorMessage("");
      setJobStatus(
        orderedFiles.length === FULL_GUIDED_VIEW_NAMES.length
          ? "All nine views captured. Confirm consent and upload for reconstruction."
          : `${activeGuidedView.replace("_", " ")} view captured. Continue with the next guided pose.`,
      );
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
        const durationMs = recordingStartedAtRef.current
          ? Date.now() - recordingStartedAtRef.current
          : 0;
        recordingStartedAtRef.current = null;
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
        if (durationMs < 5000) {
          setErrorMessage("Record at least 5 seconds to capture a turntable sequence.");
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
      recordingStartedAtRef.current = Date.now();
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
      setSavedAvatars(await getSavedAvatars());
      setJobStatus("Synthetic reconstruction complete.");
    } catch (error) {
      setErrorMessage(error instanceof Error ? error.message : "Could not run the synthetic scan.");
    } finally {
      setLoading(false);
    }
  };

  const handleUpload = async () => {
    if (!uploadFiles.length || !consent) return;
    if (![1, 3, 9].includes(uploadFiles.length)) {
      setErrorMessage("Choose one photo/video, three legacy views, or nine full views.");
      return;
    }
    if (uploadFiles.reduce((total, file) => total + file.size, 0) > 250 * 1024 * 1024) {
      setErrorMessage("Choose a photo or video smaller than 250 MB.");
      return;
    }
    if (
      (uploadFiles.length === 3 || uploadFiles.length === 9)
      && uploadFiles.some((file) => !file.type.startsWith("image/"))
    ) {
      setErrorMessage("Guided multi-view capture accepts still photos, not videos.");
      return;
    }

    setLoading(true);
    setErrorMessage("");
    setJobStatus("Uploading media...");
    try {
      const { session, job } = await uploadScan(
        uploadFiles,
        consent,
        uploadFiles.length === 9 ? FULL_GUIDED_VIEW_NAMES : undefined,
      );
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
      setSavedAvatars(await getSavedAvatars());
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
    const body = target.startsWith("nose_")
        ? { nose: { [target]: { position_xyz: xyz } } }
        : target === "neck_chain_curve"
          ? {
            neck: {
              neck_chain_curve: (anchors?.neck?.neck_chain_curve ?? []).map(
                (frame, index) => index === 6 ? { ...frame, position_xyz: xyz } : frame,
              ),
            },
          }
          : {
              [earSide]: {
                [earAnnotationTarget]: { position_xyz: xyz },
              },
            };
    try {
      const res = await fetch(`${API_BASE}/api/v1/sessions/${sessionId}/anchors`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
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

  const handleDeleteEarAnnotation = async () => {
    if (!sessionId) return;
    setErrorMessage("");
    try {
      setAnchors(
        await deleteSessionAnnotation(sessionId, earSide, earAnnotationTarget),
      );
      setJobStatus(`Deleted ${earAnnotationTarget} annotation.`);
    } catch (error) {
      setErrorMessage(
        error instanceof Error
          ? error.message
          : "Could not delete the ear annotation.",
      );
    }
  };

  const loadSavedAvatar = async (avatar: SavedAvatar) => {
    setLoading(true);
    setErrorMessage("");
    setUploadFiles([]);
    setCapturedViews({});
    try {
      setSessionId(avatar.session_id);
      setHeadGlbUrl(new URL(avatar.head_url, API_BASE).toString());
      setAnchors(await getSavedAvatarAnchors(avatar.session_id));
      applyAppearanceProfile(await getSessionAppearance(avatar.session_id));
      setPickLandmarkMode(false);
      setJobStatus(`Loaded saved ${avatar.name} avatar.`);
    } catch (error) {
      setErrorMessage(error instanceof Error ? error.message : "Could not reload this saved avatar.");
    } finally {
      setLoading(false);
    }
  };

  const scrollCarousel = (direction: -1 | 1) => {
    jewelryCarouselRef.current?.scrollBy({
      left: direction * 260,
      behavior: "smooth",
    });
  };

  const handleTargetChange = (nextTarget: AttachmentTarget) => {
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

  const activeAnchor = target === "lobe" || target === "helix"
    ? anchors?.ears?.[earSide]?.targets?.[target] ?? null
    : target.startsWith("nose_")
      ? anchors?.nose?.[target] ?? null
      : anchors?.neck?.neck_chain_curve?.[6] ?? null;
  const selectedAsset = jewelryAssets.find((asset) => asset.id === selectedAssetId) ?? null;
  const handlePhotoPlacement = (event: React.PointerEvent<HTMLDivElement>) => {
    const image = photoImageRef.current;
    if (!image || !image.naturalWidth || !image.naturalHeight) return;
    const rect = image.getBoundingClientRect();
    const scale = Math.min(
      rect.width / image.naturalWidth,
      rect.height / image.naturalHeight,
    );
    const contentWidth = image.naturalWidth * scale;
    const contentHeight = image.naturalHeight * scale;
    const offsetX = (rect.width - contentWidth) * 0.5;
    const offsetY = (rect.height - contentHeight) * 0.5;
    const u = (event.clientX - rect.left - offsetX) / contentWidth;
    const v = (event.clientY - rect.top - offsetY) / contentHeight;
    setMaskCenterUv([
      Math.min(1, Math.max(0, u)),
      Math.min(1, Math.max(0, v)),
    ]);
  };

  const handleComparisonMove = (event: React.PointerEvent<HTMLDivElement>) => {
    if (!comparisonDragging) return;
    const rect = comparisonStageRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0) return;
    const next = ((event.clientX - rect.left) / rect.width) * 100;
    setComparisonPosition(Math.min(95, Math.max(5, next)));
  };

  const handleRenderTryOn = async () => {
    if (!sessionId || !selectedAsset) {
      setTryOnStatus("Upload/reconstruct a photo and select jewellery first.");
      return;
    }
    setLoading(true);
    setTryOnStatus("Preparing anatomical mask and angle-matched jewellery reference...");
    setErrorMessage("");
    try {
      const result = await renderPhotorealisticTryOn(sessionId, {
        jewelry_id: selectedAsset.id,
        slot: tryOnSlotForTarget(target, earSide),
        metal_finish: metalFinish,
        size_scale: jewelrySize,
        cloud_consent: cloudConsent,
        body_template: bodyTemplate,
        mask_center_uv: maskCenterUv,
      });
      if (!result.image_url) {
        setTryOnImageUrl(null);
        setStudioBeforeUrl(null);
        setTryOnStatus(
          result.fallback_reason
            ? `${result.fallback_reason} Local 3D Fit View remains available.`
            : "Gemini unavailable. Local 3D Fit View remains available.",
        );
        setStudioMode("3d_fit");
        return;
      }
      setTryOnImageUrl(new URL(result.image_url, API_BASE).toString());
      setStudioBeforeUrl(
        result.studio_before_url
          ? new URL(result.studio_before_url, API_BASE).toString()
          : null,
      );
      setStudioMode("before_after");
      setTryOnStatus(
        result.status === "offline"
          ? "Local studio portrait generated. Cloud Gemini unavailable."
          : result.cache_hit
            ? "Loaded cached photorealistic try-on."
            : "Photorealistic try-on generated.",
      );
    } catch (error) {
      setTryOnImageUrl(null);
      setStudioBeforeUrl(null);
      setTryOnStatus(
        error instanceof Error
          ? `${error.message} Local 3D Fit View remains available.`
          : "Could not render. Local 3D Fit View remains available.",
      );
      setStudioMode("3d_fit");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (!sessionId || !selectedAsset) return;
    void handleRenderTryOn();
  }, [
    sessionId,
    selectedAsset?.id,
    target,
    earSide,
    metalFinish,
    jewelrySize,
    bodyTemplate,
    cloudConsent,
    maskCenterUv,
  ]);

  const orderedJewelryAssets = [...jewelryAssets].sort((a, b) => {
    const order = [
      "Royal Jhumka",
      "Solitaire Halo Stud",
      "Classic Huggie Hoop",
      "Sculpted Helix Cuff",
      "Diamond Nose Pin",
      "Gold Nath Ring",
      "Gold Cuban Chain",
      "Gold Rope Chain",
      "Diamond Pendant Chain",
      "Pendant Necklace",
    ];
    return order.indexOf(a.name) - order.indexOf(b.name);
  }).filter((asset) => {
    if (jewelryFilter === "all") return true;
    if (jewelryFilter === "male") {
      return !["Royal Jhumka", "Diamond Pendant Chain", "Pendant Necklace"].includes(asset.name);
    }
    return [
      "Royal Jhumka",
      "Classic Huggie Hoop",
      "Solitaire Halo Stud",
      "Sculpted Helix Cuff",
      "Diamond Nose Pin",
      "Diamond Pendant Chain",
      "Pendant Necklace",
    ].includes(asset.name);
  });
  const jewelryGlbUrl = selectedAsset
    ? new URL(selectedAsset.glb_url, `${API_BASE}/`).toString()
    : null;
  const photoUrl = uploadFiles.some((file) => file.type.startsWith("image/")) && uploadPreviewUrl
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
  const modelCard: React.CSSProperties = modelExpanded
    ? {
        position: "fixed",
        inset: 16,
        zIndex: 1000,
        background: "#F4F1EC",
        padding: 12,
        border: "1px solid #454b56",
        borderRadius: 16,
        display: "flex",
        flexDirection: "column",
      }
    : {
        position: "absolute",
        right: 16,
        bottom: 16,
        zIndex: 7,
        width: 210,
        height: 240,
        minHeight: 0,
        overflow: "visible",
        boxSizing: "border-box",
        background: "#F4F1EC",
        padding: 8,
        border: "1px solid rgba(255,255,255,.2)",
        borderRadius: 14,
        boxShadow: "0 12px 36px rgba(0,0,0,.4)",
      };

  return (
    <main style={{ maxWidth: 1440, margin: "0 auto", padding: "24px clamp(14px, 3vw, 36px)", color: "#1b1b1b", background: "#F4F1EC", minHeight: "100vh" }}>
      <header style={{ display: "flex", flexWrap: "wrap", justifyContent: "space-between", alignItems: "center", gap: 12, marginBottom: 18, padding: "12px 14px", border: "1px solid #2d323d", borderRadius: 16, background: "#151820", position: "relative" }}>
        <div style={{ position: "absolute", left: "50%", transform: "translateX(-50%)", textAlign: "center", pointerEvents: "none" }}>
          <h1 style={{ margin: 0, fontSize: 22 }}>JewelFit</h1>
          <p style={{ margin: "4px 0 0", color: "#c5a35b", fontSize: 12, letterSpacing: ".08em" }}>
            Try • Explore • Choose
          </p>
        </div>
        <input
          ref={fileInputRef}
          type="file"
          multiple
          accept="image/jpeg,image/png,image/webp,video/mp4,video/quicktime,video/x-msvideo,video/x-matroska,video/webm"
          onChange={(event) => {
            const files = Array.from(event.target.files ?? []);
            if (![1, 3, 9].includes(files.length)) {
              setErrorMessage("Choose one photo/video, three legacy views, or nine full views.");
              return;
            }
            if (
              (files.length === 3 || files.length === 9)
              && files.some((file) => !file.type.startsWith("image/"))
            ) {
              setErrorMessage("Guided multi-view upload requires still photos.");
              return;
            }
            setSourceMedia(files);
            setErrorMessage("");
          }}
          style={{ display: "none" }}
        />
        <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 7 }}>
          <button type="button" onClick={() => fileInputRef.current?.click()} style={{ ...controlButton, background: "#f5c96b", color: "#171717", fontWeight: 700 }}>
            Upload Photo
          </button>
          <button type="button" onClick={() => cameraActive ? stopCamera() : void startCamera()} disabled={loading || recording} style={controlButton}>
            {cameraActive ? "Stop Camera" : "Capture Photo"}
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
              ["22k_yellow_gold", "22k Yellow Gold"],
              ["18k_yellow_gold", "18k Yellow Gold"],
              ["white_gold", "White Gold"],
              ["18k_rose_gold", "18k Rose Gold"],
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
          <span aria-label="Body template" style={{ display: "flex", gap: 4 }}>
            {(["male", "female"] as const).map((template) => (
              <button
                key={template}
                type="button"
                aria-pressed={bodyTemplate === template}
                onClick={() => handleBodyTemplateChange(template)}
                style={{
                  ...controlButton,
                  padding: "8px 10px",
                  borderColor: bodyTemplate === template ? "#f5c96b" : "#343943",
                  textTransform: "capitalize",
                }}
              >
                {template}
              </button>
            ))}
          </span>
        </div>
      </header>

      <section
        aria-label="Side-by-side photo and 3D try-on studio"
        style={{
          display: "grid",
          gridTemplateColumns: "minmax(0, 1fr)",
          position: "relative",
          gap: 12,
          height: "min(72vh, 760px)",
          minHeight: 500,
          marginBottom: 18,
        }}
      >
        <div
          ref={comparisonStageRef}
          onPointerMove={handleComparisonMove}
          onPointerUp={() => setComparisonDragging(false)}
          onPointerCancel={() => setComparisonDragging(false)}
          style={{
            position: "relative",
            width: "100%",
            height: "100%",
            minHeight: 0,
            overflow: "visible",
            borderRadius: 16,
            border: "1px solid #2d323d",
            background: "#F4F1EC",
          }}
        >
          <div style={{ position: "absolute", left: 14, right: 14, top: 14, zIndex: 4, display: "flex", gap: 6 }}>
            {([
              ["after", "After · Wearing Jewellery"],
              ["before_after", "Before & After"],
              ["3d_fit", "3D Model"],
            ] as const).map(([mode, label]) => (
              <button
                key={mode}
                type="button"
                aria-pressed={studioMode === mode}
                onClick={() => setStudioMode(mode)}
                style={{
                  ...controlButton,
                  padding: "7px 9px",
                  fontSize: 11,
                  borderColor: studioMode === mode ? "#f5c96b" : "#343943",
                  background: "rgba(17,20,26,.92)",
                }}
              >
                {label}
              </button>
            ))}
          </div>
          {studioMode === "3d_fit" ? (
            <TryOnCanvas
              canvasHeight="100%"
              headGlbUrl={headGlbUrl}
              jewelryGlbUrl={jewelryGlbUrl}
              anchor={activeAnchor}
              metalFinish={metalFinish}
              cameraPreset={cameraPreset}
              earSide={earSide}
              anchorTarget={target}
              jewelryScale={jewelrySize}
              defaultScaleMm={selectedAsset?.default_scale_mm ?? 10}
              offsetMm={offsetMm}
              pickLandmarkMode={false}
              anchors={anchors}
              neckChainAnchors={anchors?.neck?.neck_chain_curve}
              showJewelry={showJewelry}
              showWireframe={showWireframe}
              showLandmarks={showLandmarks}
              showAnchors={showAnchors}
              onError={setErrorMessage}
            />
          ) : (
            <>
              <video
                ref={captureVideoRef}
                autoPlay
                muted
                playsInline
                aria-label="Live camera preview"
                style={{
                  display: cameraActive ? "block" : "none",
                  position: "absolute",
                  inset: 0,
                  width: "100%",
                  height: "100%",
                  objectFit: "cover",
                  borderRadius: 16,
                  background: "#0b0d11",
                  transform: "scaleX(-1)",
                }}
              />
              {photoUrl && studioMode === "after" && (
                <img
                  ref={photoImageRef}
                  src={tryOnImageUrl ?? studioBeforeUrl ?? photoUrl}
                  alt="Photorealistic on-me jewellery try-on"
                  hidden={cameraActive}
                  onPointerDown={(event) => {
                    if (cameraActive) return;
                    event.currentTarget.setPointerCapture(event.pointerId);
                    setPlacementDragging(true);
                    handlePhotoPlacement(event);
                  }}
                  onPointerMove={(event) => {
                    if (placementDragging) handlePhotoPlacement(event);
                  }}
                  onPointerUp={() => setPlacementDragging(false)}
                  onPointerCancel={() => setPlacementDragging(false)}
                  style={{
                    position: "absolute",
                    inset: 0,
                    width: "100%",
                    height: "100%",
                    objectFit: "contain",
                    cursor: "crosshair",
                  }}
                />
              )}
              {photoUrl && studioMode === "before_after" && (
                <>
                  <span style={{
                    position: "absolute",
                    left: 18,
                    top: 58,
                    zIndex: 5,
                    padding: "7px 12px",
                    borderRadius: 999,
                    background: "rgba(255,255,255,.92)",
                    color: "#1b1b1b",
                    fontSize: 12,
                    fontWeight: 800,
                    boxShadow: "0 4px 14px rgba(0,0,0,.12)",
                  }}>
                    Before
                  </span>
                  <span style={{
                    position: "absolute",
                    right: 18,
                    top: 58,
                    zIndex: 5,
                    padding: "7px 12px",
                    borderRadius: 999,
                    background: "#f5c96b",
                    color: "#171717",
                    fontSize: 12,
                    fontWeight: 800,
                    boxShadow: "0 4px 14px rgba(0,0,0,.12)",
                  }}>
                    After
                  </span>
                  <img
                    ref={photoImageRef}
                    src={studioBeforeUrl ?? photoUrl}
                    alt="Original customer photo"
                    onPointerDown={(event) => {
                      event.currentTarget.setPointerCapture(event.pointerId);
                      setPlacementDragging(true);
                      handlePhotoPlacement(event);
                    }}
                    onPointerMove={(event) => {
                      if (placementDragging) handlePhotoPlacement(event);
                    }}
                    onPointerUp={() => setPlacementDragging(false)}
                    onPointerCancel={() => setPlacementDragging(false)}
                    style={{ position: "absolute", inset: 0, width: "100%", height: "100%", objectFit: "contain", cursor: "crosshair" }}
                  />
                  {tryOnImageUrl && (
                    <img
                      src={tryOnImageUrl}
                      alt="Photorealistic try-on comparison"
                      style={{
                        position: "absolute",
                        inset: 0,
                        width: "100%",
                        height: "100%",
                        objectFit: "contain",
                        clipPath: `inset(0 0 0 ${comparisonPosition}%)`,
                        pointerEvents: "none",
                      }}
                    />
                  )}
                  <div
                    onPointerDown={(event) => {
                      event.currentTarget.setPointerCapture(event.pointerId);
                      setComparisonDragging(true);
                    }}
                    style={{
                      position: "absolute",
                      left: `${comparisonPosition}%`,
                      top: 0,
                      bottom: 0,
                      width: 2,
                      background: "#ffffff",
                      zIndex: 6,
                      cursor: "ew-resize",
                      touchAction: "none",
                    }}
                  >
                    <span style={{
                      position: "absolute",
                      left: "50%",
                      top: "50%",
                      width: 38,
                      height: 38,
                      borderRadius: "50%",
                      background: "#ffffff",
                      border: "2px solid #f5c96b",
                      boxShadow: "0 4px 16px rgba(0,0,0,.25)",
                      transform: "translate(-50%, -50%)",
                      display: "grid",
                      placeItems: "center",
                      color: "#1b1b1b",
                      fontWeight: 800,
                      fontSize: 13,
                      pointerEvents: "none",
                    }}>
                      &lt;&gt;
                    </span>
                  </div>
                </>
              )}
              {maskCenterUv && (
                <span
                  aria-label="Try-on placement point"
                  style={{
                    position: "absolute",
                    left: `${maskCenterUv[0] * 100}%`,
                    top: `${maskCenterUv[1] * 100}%`,
                    zIndex: 3,
                    width: 14,
                    height: 14,
                    borderRadius: "50%",
                    border: "2px solid #f5c96b",
                    background: "rgba(245,201,107,.25)",
                    transform: "translate(-50%, -50%)",
                    pointerEvents: "none",
                  }}
                />
              )}
              {!photoUrl && !cameraActive && (
                <div style={{ position: "absolute", inset: 0, display: "grid", placeItems: "center", color: "#9aa4b2", textAlign: "center", padding: 24 }}>
                  <div>
                    <strong style={{ display: "block", color: "#e5e7eb", marginBottom: 8 }}>Your photo becomes the try-on stage</strong>
                    Upload a face photo or capture three guided views to create a reusable 3D avatar.
                  </div>
                </div>
              )}
            </>
          )}
          <div style={{ position: "absolute", left: 14, right: 14, bottom: 14, zIndex: 5, display: "grid", gap: 8 }}>
            {cameraActive && (
              <div style={{ padding: 9, borderRadius: 10, background: "rgba(7,9,12,.78)", color: "#e5e7eb", fontSize: 11 }}>
                Pose: {GUIDED_VIEW_LABELS[activeGuidedView]}
                {" · "}Lighting {liveQuality.initialized && liveQuality.luma >= 30 && liveQuality.luma <= 220 ? "good" : "adjust"}
                {" · "}Focus {liveQuality.initialized && liveQuality.sharpness >= 8 ? "good" : "hold still"}
              </div>
            )}
            <div style={{ display: "flex", flexWrap: "wrap", justifyContent: "center", gap: 6 }}>
              {studioMode !== "3d_fit" && (
                <button
                  type="button"
                  onClick={() => void handleRenderTryOn()}
                  disabled={loading || !sessionId || !selectedAsset}
                  style={{ ...controlButton, background: "#f5c96b", color: "#171717", fontWeight: 700 }}
                >
                  {loading ? "Rendering…" : "Render Photorealistic Look"}
                </button>
              )}
              {cameraActive ? (
                <>
                  {FULL_GUIDED_VIEW_NAMES.map((view) => (
                    <button
                      key={view}
                      type="button"
                      aria-pressed={activeGuidedView === view}
                      onClick={() => setActiveGuidedView(view)}
                      disabled={recording || loading}
                      style={{
                        ...controlButton,
                        padding: "7px 9px",
                        borderColor: activeGuidedView === view ? "#f5c96b" : "#343943",
                        background: "rgba(17,20,26,.92)",
                      }}
                    >
                      {capturedViews[view] ? "✓ " : ""}{GUIDED_VIEW_LABELS[view]}
                    </button>
                  ))}
                  <button type="button" onClick={captureGuidedView} disabled={recording || loading} style={controlButton}>
                    Capture view
                  </button>
                </>
              ) : (
                <>
                  <button type="button" onClick={() => fileInputRef.current?.click()} style={{ ...controlButton, background: "#f5c96b", color: "#171717", fontWeight: 700 }}>
                    Upload Photo
                  </button>
                  <button type="button" onClick={startCamera} disabled={loading} style={controlButton}>
                    Start Guided Capture
                  </button>
                </>
              )}
            </div>
            {tryOnStatus && (
              <div style={{ padding: "6px 9px", borderRadius: 8, background: "rgba(7,9,12,.78)", color: "#dbeafe", fontSize: 11, textAlign: "center" }}>
                {tryOnStatus}
              </div>
            )}
          </div>
        </div>

        <section
            aria-label="Interactive 3D model viewer"
            style={modelCard}
          >
            <header style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, padding: "2px 2px 8px" }}>
              <strong style={{ fontSize: 13 }}>3D Model</strong>
              <div style={{ display: "flex", gap: 6 }}>
                {modelExpanded && (
                  <>
                    <select
                      aria-label="Ear annotation target"
                      value={earAnnotationTarget}
                      onChange={(event) =>
                        setEarAnnotationTarget(event.target.value as EarAnnotationTarget)
                      }
                      style={{ ...controlButton, padding: "5px 8px", fontSize: 11 }}
                    >
                      <option value="lobe_tip">Ear lobe</option>
                      <option value="tragus">Tragus</option>
                      <option value="ear_attachment">Ear attachment / piercing</option>
                      <option value="helix_apex">Helix apex</option>
                      <option value="helix_reference">Helix reference</option>
                    </select>
                    <button type="button" onClick={() => setPickLandmarkMode((value) => !value)} style={{ ...controlButton, padding: "5px 8px", fontSize: 11 }}>
                      {pickLandmarkMode ? "Cancel 3D pick" : "Mark 3D ear point"}
                    </button>
                    <button type="button" onClick={() => void handleDeleteEarAnnotation()} disabled={!sessionId} style={{ ...controlButton, padding: "5px 8px", fontSize: 11 }}>
                      Delete point
                    </button>
                    <button type="button" onClick={() => setShowWireframe((value) => !value)} aria-pressed={showWireframe} style={{ ...controlButton, padding: "5px 8px", fontSize: 11 }}>Wireframe</button>
                    <button type="button" onClick={() => setShowLandmarks((value) => !value)} aria-pressed={showLandmarks} style={{ ...controlButton, padding: "5px 8px", fontSize: 11 }}>Landmarks</button>
                    <button type="button" onClick={() => setShowAnchors((value) => !value)} aria-pressed={showAnchors} style={{ ...controlButton, padding: "5px 8px", fontSize: 11 }}>Anchors</button>
                    <button type="button" onClick={() => setShowJewelry((value) => !value)} aria-pressed={showJewelry} style={{ ...controlButton, padding: "5px 8px", fontSize: 11 }}>
                      {showJewelry ? "Before" : "After"}
                    </button>
                    <button type="button" onClick={() => setCameraPreset("front")} style={{ ...controlButton, padding: "5px 8px", fontSize: 11 }}>Front</button>
                    <button type="button" onClick={() => setCameraPreset("left_profile")} style={{ ...controlButton, padding: "5px 8px", fontSize: 11 }}>Left profile</button>
                    <button type="button" onClick={() => setCameraPreset("right_profile")} style={{ ...controlButton, padding: "5px 8px", fontSize: 11 }}>Right profile</button>
                  </>
                )}
                <button type="button" onClick={() => setModelExpanded((value) => !value)} aria-label={modelExpanded ? "Exit fullscreen 3D model" : "Expand 3D model"} style={{ ...controlButton, padding: "5px 9px" }}>
                  {modelExpanded ? "×" : "⛶"}
                </button>
              </div>
            </header>
            <div style={{ flex: 1, minHeight: 0, height: modelExpanded ? undefined : "calc(100% - 34px)" }}>
              <TryOnCanvas
                canvasHeight={modelExpanded ? "calc(100vh - 92px)" : "100%"}
                headGlbUrl={headGlbUrl}
                jewelryGlbUrl={jewelryGlbUrl}
                anchor={activeAnchor}
                metalFinish={metalFinish}
                cameraPreset={cameraPreset}
                earSide={earSide}
                anchorTarget={target}
                jewelryScale={jewelrySize}
                defaultScaleMm={selectedAsset?.default_scale_mm ?? 10}
                offsetMm={offsetMm}
                pickLandmarkMode={pickLandmarkMode}
                anchors={anchors}
                neckChainAnchors={anchors?.neck?.neck_chain_curve}
                showJewelry={showJewelry}
                showWireframe={showWireframe}
                showLandmarks={showLandmarks}
                showAnchors={showAnchors}
                onPickPoint={handlePickPoint}
                onError={setErrorMessage}
              />
            </div>
          </section>
      </section>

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
                <span style={{ display: "block", marginTop: 2, color: "#9aa4b2", fontSize: 9 }}>
                  {asset.category === "nose_pin" || asset.category === "nose_ring"
                    ? "Nose jewelry"
                    : asset.category === "necklace"
                      ? "Necklace"
                      : asset.anchor_target === "helix" ? "Helix cuff" : "Earring"}
                </span>
              </button>
            );
          })}
          {jewelryAssets.length === 0 && <span style={{ color: "#9aa4b2", fontSize: 13 }}>Loading jewelry designs…</span>}
        </div>
        <button type="button" aria-label="Next jewelry designs" onClick={() => scrollCarousel(1)} style={{ ...controlButton, padding: "9px 12px", fontSize: 18 }}>›</button>
        <label style={{ display: "grid", gap: 4, minWidth: 104, color: "#cbd5e1", fontSize: 10 }}>
          Jewellery filter
          <select
            aria-label="Jewellery recommendation filter"
            value={jewelryFilter}
            onChange={(event) => setJewelryFilter(event.target.value as "all" | "male" | "female")}
            style={{ ...controlButton, padding: "7px 8px" }}
          >
            <option value="all">All Jewellery</option>
            <option value="male">Male Recommended</option>
            <option value="female">Female Recommended</option>
          </select>
        </label>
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
            <span style={{ display: "block", marginBottom: 6, color: "#cbd5e1" }}>One photo/video, three legacy views, or nine full views (250 MB total max)</span>
            <span style={{ color: "#9aa4b2", fontSize: 12 }}>
              {uploadFiles.length ? uploadFiles.map((file) => file.name).join(" • ") : "No media selected"}
            </span>
            <span style={{ display: "block", marginTop: 4, color: "#778293", fontSize: 11 }}>
              For three photos, select front, left 45°, then right 45°.
            </span>
            <button type="button" onClick={() => fileInputRef.current?.click()} style={{ ...controlButton, display: "block", marginTop: 8, padding: "7px 10px", fontSize: 12 }}>Choose media</button>
          </div>
          <label style={{ flex: "1 1 220px", display: "grid", gap: 5, color: "#cbd5e1", fontSize: 12 }}>
            Reuse a saved avatar
            <select
              aria-label="Saved avatar"
              value=""
              onChange={(event) => {
                const avatar = savedAvatars.find((item) => item.session_id === event.target.value);
                if (avatar) void loadSavedAvatar(avatar);
              }}
              disabled={loading || savedAvatars.length === 0}
              style={{ ...controlButton, width: "100%" }}
            >
              <option value="">{savedAvatars.length ? "Select saved avatar…" : "No saved avatars yet"}</option>
              {savedAvatars.map((avatar) => (
                <option key={avatar.session_id} value={avatar.session_id}>
                  {avatar.name}
                </option>
              ))}
            </select>
          </label>
          <label style={{ flex: "1 1 300px", fontSize: 12, color: "#cbd5e1" }}>
            <input type="checkbox" checked={consent} onChange={(event) => setConsent(event.target.checked)} style={{ marginRight: 8 }} />
            I consent to local processing; media stays on this machine.
          </label>
          <label style={{ flex: "1 1 300px", fontSize: 12, color: "#cbd5e1" }}>
            <input type="checkbox" checked={cloudConsent} onChange={(event) => setCloudConsent(event.target.checked)} style={{ marginRight: 8 }} />
            Allow Gemini Photorealistic Try-On (cloud processing).
          </label>
          <button type="button" onClick={handleUpload} disabled={loading || recording || !uploadFiles.length || !consent} style={controlButton}>
            {loading ? "Processing..." : "Upload & Reconstruct"}
          </button>
        </div>
        <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 10, marginTop: 12, paddingTop: 12, borderTop: "1px solid #2d323d" }}>
          <span style={{ flexBasis: "100%", fontSize: 12, color: "#9aa4b2" }}>Or capture yourself live. Camera access stays in this browser until you upload.</span>
          {!cameraActive ? (
            <button type="button" onClick={startCamera} disabled={loading} style={controlButton}>Start live camera</button>
          ) : (
            <>
              <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 6 }}>
                {FULL_GUIDED_VIEW_NAMES.map((view) => (
                  <button
                    key={view}
                    type="button"
                    aria-pressed={activeGuidedView === view}
                    onClick={() => setActiveGuidedView(view)}
                    disabled={recording || loading}
                    style={{
                      ...controlButton,
                      padding: "7px 9px",
                      borderColor: activeGuidedView === view ? "#f5c96b" : "#343943",
                      color: capturedViews[view] ? "#86efac" : undefined,
                    }}
                  >
                    {capturedViews[view] ? "✓ " : ""}{GUIDED_VIEW_LABELS[view]}
                  </button>
                ))}
              </div>
              <div aria-label={`Pose guidance: target yaw ${GUIDED_VIEW_YAW[activeGuidedView]} degrees`} style={{ display: "flex", alignItems: "center", gap: 8, color: "#cbd5e1", fontSize: 12 }}>
                <span aria-hidden="true" style={{ display: "grid", placeItems: "center", width: 34, height: 34, border: "1px solid #566171", borderRadius: "50%", color: "#f5c96b", fontSize: 20, transform: `rotate(${GUIDED_VIEW_YAW[activeGuidedView]}deg)` }}>↑</span>
                Aim for {GUIDED_VIEW_LABELS[activeGuidedView]} ({GUIDED_VIEW_YAW[activeGuidedView]}°)
              </div>
              <button type="button" onClick={captureGuidedView} disabled={recording || loading} style={controlButton}>
                Capture {activeGuidedView.replace("_", " ")} view
              </button>
              <button type="button" onClick={capturePhoto} disabled={recording || loading} style={controlButton}>Capture single photo</button>
              <div role="status" style={{ color: "#cbd5e1", fontSize: 11 }}>
                Lighting: {liveQuality.initialized && liveQuality.luma >= 30 && liveQuality.luma <= 220 ? "good" : "adjust light"}
                {" · "}
                Sharpness: {liveQuality.initialized && liveQuality.sharpness >= 8 ? "good" : "hold still"}
              </div>
              {recording ? (
                <button type="button" onClick={() => recorderRef.current?.stop()} disabled={loading || recordingSeconds < 5} style={controlButton}>Stop video ({recordingSeconds}s / 8s)</button>
              ) : (
                <button type="button" onClick={startRecording} disabled={loading} style={controlButton}>Record turntable video (5–8s)</button>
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
        {(["X", "Y", "Z"] as const).map((axis, index) => (
          <label key={axis} style={{ display: "grid", gap: 4, minWidth: 100, color: "#aab2bf", fontSize: 11 }}>
            Offset {axis} (mm)
            <input
              aria-label={`Jewelry offset ${axis}`}
              type="range"
              min={-10}
              max={10}
              step={0.5}
              value={offsetMm[index]}
              onChange={(event) => {
                const next = [...offsetMm] as [number, number, number];
                next[index] = Number(event.target.value);
                setOffsetMm(next);
              }}
              style={{ accentColor: "#f5c96b" }}
            />
          </label>
        ))}
      </section>
    </main>
  );
}
