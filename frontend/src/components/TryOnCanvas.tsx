"use client";

import React, { useEffect, useRef } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import type { AnchorFrame, AttachmentTarget, EarAnchorsResponse } from "@/lib/api";

export type MetalFinish = "yellow_gold" | "white_gold" | "rose_gold";
export type CameraPreset =
  | "front"
  | "left_ear"
  | "right_ear"
  | "left_profile"
  | "right_profile"
  | "three_quarter";

interface TryOnCanvasProps {
  canvasHeight?: string;
  headGlbUrl: string | null;
  jewelryGlbUrl: string | null;
  anchor: AnchorFrame | null;
  earSide?: "left" | "right";
  anchorTarget?: AttachmentTarget;
  jewelryScale?: number;
  defaultScaleMm?: number;
  metalFinish: MetalFinish;
  cameraPreset: CameraPreset;
  offsetMm: [number, number, number];
  pickLandmarkMode: boolean;
  anchors?: EarAnchorsResponse | null;
  neckChainAnchors?: AnchorFrame[];
  showJewelry?: boolean;
  showWireframe?: boolean;
  showLandmarks?: boolean;
  showAnchors?: boolean;
  onPickPoint?: (xyz: [number, number, number]) => void;
  onError?: (message: string) => void;
}

const METAL_COLORS: Record<MetalFinish, { color: number; metalness: number; roughness: number }> = {
  yellow_gold: { color: 0xf5c96b, metalness: 0.94, roughness: 0.18 },
  white_gold: { color: 0xe8edf2, metalness: 0.96, roughness: 0.14 },
  rose_gold: { color: 0xe8a598, metalness: 0.93, roughness: 0.2 },
};

function createGemMaterial(pearl: boolean): THREE.MeshPhysicalMaterial {
  return new THREE.MeshPhysicalMaterial({
    color: pearl ? 0xfff7ec : 0xffffff,
    metalness: 0,
    roughness: pearl ? 0.14 : 0.04,
    clearcoat: 1,
    clearcoatRoughness: pearl ? 0.1 : 0.025,
    sheen: pearl ? 0.35 : 0,
    sheenColor: pearl ? 0xffe8d1 : 0xffffff,
    sheenRoughness: 0.2,
    ior: pearl ? 1.5 : 2.2,
    flatShading: false,
  });
}

function frameHeadCamera(
  camera: THREE.PerspectiveCamera,
  controls: OrbitControls | null,
  bounds: { center: THREE.Vector3; radius: number } | null,
  preset: CameraPreset,
  earSide: "left" | "right",
): void {
  const center = bounds?.center.clone() ?? new THREE.Vector3(0, -5, 0);
  const radius = bounds?.radius ?? 150;
  const frontDirection = new THREE.Vector3(0, 0, 1);
  if (preset !== "front") {
    const side =
      preset === "left_ear" || preset === "left_profile"
        ? "left"
        : preset === "right_ear" || preset === "right_profile"
          ? "right"
          : earSide;
    const sign = side === "left" ? -1 : 1;
    const angle =
      preset === "left_profile" || preset === "right_profile" ? 90 : 42;
    frontDirection.set(
      sign * Math.sin(THREE.MathUtils.degToRad(angle)),
      0,
      Math.cos(THREE.MathUtils.degToRad(angle)),
    );
  }
  const distance = Math.max(radius / Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * 1.45, 180);
  camera.position.copy(center).add(frontDirection.multiplyScalar(distance));
  camera.near = Math.max(0.1, distance / 1000);
  camera.far = distance * 5;
  camera.updateProjectionMatrix();
  if (controls) {
    controls.target.copy(center);
    controls.update();
  } else {
    camera.lookAt(center);
  }
}

export default function TryOnCanvas({
  canvasHeight = "320px",
  headGlbUrl,
  jewelryGlbUrl,
  anchor,
  earSide = "left",
  anchorTarget = "lobe",
  jewelryScale = 1,
  defaultScaleMm = 10,
  metalFinish,
  cameraPreset,
  offsetMm,
  pickLandmarkMode,
  anchors = null,
  neckChainAnchors = [],
  showJewelry = true,
  showWireframe = false,
  showLandmarks = false,
  showAnchors = false,
  onPickPoint,
  onError,
}: TryOnCanvasProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const sceneRef = useRef<THREE.Scene | null>(null);
  const cameraRef = useRef<THREE.Camera | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);
  const headGroupRef = useRef<THREE.Group>(new THREE.Group());
  const jewelryGroupRef = useRef<THREE.Group>(new THREE.Group());
  const overlayGroupRef = useRef<THREE.Group>(new THREE.Group());
  const jewelryBaseScaleRef = useRef(1);
  const jewelryScaleRef = useRef(jewelryScale);
  const jewelryBoundsRef = useRef<THREE.Box3 | null>(null);
  const headBoundsRef = useRef<{ center: THREE.Vector3; radius: number } | null>(null);
  const cameraPresetRef = useRef(cameraPreset);
  const earSideRef = useRef(earSide);
  cameraPresetRef.current = cameraPreset;
  earSideRef.current = earSide;
  jewelryScaleRef.current = jewelryScale;

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x11141a);
    sceneRef.current = scene;

    const width = Math.max(container.clientWidth, 1);
    const height = Math.max(container.clientHeight, 1);
    const camera = new THREE.PerspectiveCamera(40, width / height, 1, 2000);
    camera.position.set(0, 0, 340);
    cameraRef.current = camera;

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: false,
      preserveDrawingBuffer: true,
    });
    renderer.setClearColor(0x11141a, 1);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.domElement.style.display = "block";
    renderer.domElement.style.width = "100%";
    renderer.domElement.style.height = "100%";
    renderer.setSize(width, height, false);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 0.8;
    container.appendChild(renderer.domElement);

    const pmremGenerator = new THREE.PMREMGenerator(renderer);
    const roomEnvironment = new RoomEnvironment();
    const environmentTexture = pmremGenerator.fromScene(roomEnvironment, 0.04).texture;
    scene.environment = environmentTexture;
    scene.environmentIntensity = 0.8;
    roomEnvironment.traverse((child) => {
      if (child instanceof THREE.Mesh) {
        child.geometry.dispose();
        const materials = Array.isArray(child.material) ? child.material : [child.material];
        materials.forEach((material) => material.dispose());
      }
    });
    pmremGenerator.dispose();

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controlsRef.current = controls;

    // Studio 3-point lighting
    scene.add(new THREE.AmbientLight(0xffffff, 0.35));
    scene.add(new THREE.HemisphereLight(0xfff6ed, 0x7a5c4d, 0.55));
    const key = new THREE.DirectionalLight(0xfff5e8, 1.0);
    key.position.set(160, 220, 240);
    scene.add(key);
    const rim = new THREE.DirectionalLight(0xc8dcff, 0.5);
    rim.position.set(-200, 120, -180);
    scene.add(rim);

    scene.add(headGroupRef.current);
    scene.add(overlayGroupRef.current);
    headGroupRef.current.add(jewelryGroupRef.current);

    let animId = 0;
    const animate = () => {
      animId = requestAnimationFrame(animate);
      controls?.update();
      renderer.render(scene, camera);
    };
    animate();

    const onResize = () => {
      if (!container) return;
      const nextWidth = Math.max(container.clientWidth, 1);
      const nextHeight = Math.max(container.clientHeight, 1);
      if (camera instanceof THREE.PerspectiveCamera) {
        camera.aspect = nextWidth / nextHeight;
      }
      camera.updateProjectionMatrix();
      renderer.setSize(nextWidth, nextHeight, false);
    };
    const resizeObserver = new ResizeObserver(onResize);
    resizeObserver.observe(container);
    window.addEventListener("resize", onResize);

    return () => {
      cancelAnimationFrame(animId);
      resizeObserver.disconnect();
      window.removeEventListener("resize", onResize);
      scene.environment = null;
      environmentTexture.dispose();
      renderer.dispose();
      container.removeChild(renderer.domElement);
    };
  }, []);

  // Load Head/Ear GLB
  useEffect(() => {
    const loader = new GLTFLoader();
    const group = headGroupRef.current;
    group.remove(jewelryGroupRef.current);
    group.clear();
    headBoundsRef.current = null;

    if (!headGlbUrl) return;

    loader.load(headGlbUrl, (gltf) => {
      gltf.scene.traverse((child) => {
        if (!(child instanceof THREE.Mesh)) return;
        child.geometry.computeVertexNormals();
        const materials = Array.isArray(child.material) ? child.material : [child.material];
        materials.forEach((material) => {
          if (material instanceof THREE.MeshStandardMaterial) {
            if (material.map) {
              material.map.colorSpace = THREE.SRGBColorSpace;
              material.map.needsUpdate = true;
            }
            material.flatShading = false;
            material.needsUpdate = true;
          }
        });
      });
      group.add(gltf.scene);
      const bounds = new THREE.Box3().setFromObject(gltf.scene);
      const sphere = bounds.getBoundingSphere(new THREE.Sphere());
      headBoundsRef.current = { center: sphere.center.clone(), radius: sphere.radius };
      group.add(jewelryGroupRef.current);
      const camera = cameraRef.current;
      if (camera instanceof THREE.PerspectiveCamera) {
        frameHeadCamera(
          camera,
          controlsRef.current,
          headBoundsRef.current,
          cameraPresetRef.current,
          earSideRef.current,
        );
      }
    }, undefined, () => {
      onError?.("Could not load the reconstructed 3D head.");
    });
  }, [headGlbUrl, onError]);

  // Load Jewelry GLB
  useEffect(() => {
    const loader = new GLTFLoader();
    const group = jewelryGroupRef.current;
    group.clear();

    if (!jewelryGlbUrl) {
      const fallback = new THREE.Mesh(
        new THREE.SphereGeometry(3.8, 24, 24),
        new THREE.MeshStandardMaterial(METAL_COLORS[metalFinish])
      );
      group.add(fallback);
      return;
    }

    loader.load(jewelryGlbUrl, (gltf) => {
      gltf.scene.traverse((child) => {
        if (!(child instanceof THREE.Mesh)) return;
        child.geometry.computeVertexNormals();
        const sourceMaterials = Array.isArray(child.material) ? child.material : [child.material];
        sourceMaterials.forEach((material) => {
          if (material instanceof THREE.MeshStandardMaterial) {
            material.flatShading = false;
            material.needsUpdate = true;
          }
        });
        if (child.name.startsWith("pearl_") || child.name.startsWith("gem_")) {
          const createMaterial = () => createGemMaterial(child.name.startsWith("pearl_"));
          child.material = Array.isArray(child.material)
            ? child.material.map(createMaterial)
            : createMaterial();
          return;
        }
        if (!child.name.startsWith("gold_")) return;

        const finish = METAL_COLORS[metalFinish];
        const applyFinish = (material: THREE.Material) => {
          const adjusted = material instanceof THREE.MeshStandardMaterial
            ? material.clone()
            : new THREE.MeshStandardMaterial();
          adjusted.color.setHex(finish.color);
          adjusted.metalness = finish.metalness;
          adjusted.roughness = finish.roughness;
          adjusted.flatShading = false;
          adjusted.needsUpdate = true;
          return adjusted;
        };
        child.material = Array.isArray(child.material)
          ? child.material.map(applyFinish)
          : applyFinish(child.material);
      });
      group.add(gltf.scene);
      const bounds = new THREE.Box3().setFromObject(gltf.scene);
      jewelryBoundsRef.current = bounds;
      const size = bounds.getSize(new THREE.Vector3());
      const measured = Math.max(size.x, size.y, size.z);
      jewelryBaseScaleRef.current =
        measured > 1e-6 ? defaultScaleMm / measured : 1;
      group.scale.setScalar(jewelryBaseScaleRef.current * jewelryScaleRef.current);
    }, undefined, () => {
      onError?.("Could not load the selected jewelry model.");
    });
  }, [jewelryGlbUrl, metalFinish, defaultScaleMm, onError]);

  // Align jewelry to 6-DoF ear anchor + user fine-tune nudges
  useEffect(() => {
    const group = jewelryGroupRef.current;
    if (!anchor) return;
    const [px, py, pz] = anchor.position_xyz;
    const normal = new THREE.Vector3(...anchor.normal_xyz).normalize();
    const up = new THREE.Vector3(...anchor.up_xyz).normalize();
    const right = new THREE.Vector3().crossVectors(up, normal).normalize();
    const rotMat = new THREE.Matrix4().makeBasis(right, up, normal);
    const anchorRotation = new THREE.Quaternion().setFromRotationMatrix(rotMat);
    const baseScale = jewelryBaseScaleRef.current * jewelryScale;
    let scale = baseScale;
    if (anchorTarget === "neck_chain_curve" && neckChainAnchors.length > 0) {
      const xs = neckChainAnchors.map((frame) => frame.position_xyz[0]);
      const ys = neckChainAnchors.map((frame) => frame.position_xyz[1]);
      const zs = neckChainAnchors.map((frame) => frame.position_xyz[2]);
      const curveWidth = Math.max(...xs) - Math.min(...xs);
      const curveDepth = Math.max(...zs) - Math.min(...zs);
      const centerX = (Math.max(...xs) + Math.min(...xs)) * 0.5;
      const centerY = ys.reduce((acc, val) => acc + val, 0) / ys.length;
      const centerZ = (Math.max(...zs) + Math.min(...zs)) * 0.5;
      const assetSize = jewelryBoundsRef.current?.getSize(new THREE.Vector3()) ?? new THREE.Vector3(1, 1, 1);
      const scaleX = baseScale * (curveWidth * 1.18) / Math.max(assetSize.x, 1e-6);
      const scaleY = baseScale * (curveDepth * 1.25) / Math.max(assetSize.y, 1e-6);
      group.scale.set(scaleX, Math.max(scaleX * 0.85, scaleY), baseScale);
      group.position.set(centerX + offsetMm[0], centerY + offsetMm[1], centerZ + offsetMm[2]);
      // Tilt the XY necklace loop backward around X so it wraps cleanly around the neck collar.
      group.quaternion.setFromEuler(new THREE.Euler(-THREE.MathUtils.degToRad(68), 0, 0));
      return;
    }
    group.scale.setScalar(scale);
    group.position.set(px + offsetMm[0], py + offsetMm[1], pz + offsetMm[2]);
    group.quaternion.copy(anchorRotation);
  }, [anchor, anchorTarget, earSide, jewelryScale, neckChainAnchors, offsetMm]);

  useEffect(() => {
    jewelryGroupRef.current.visible = showJewelry;
  }, [showJewelry]);

  useEffect(() => {
    headGroupRef.current.traverse((child) => {
      if (!(child instanceof THREE.Mesh)) return;
      const materials = Array.isArray(child.material) ? child.material : [child.material];
      materials.forEach((material) => {
        if (material instanceof THREE.MeshStandardMaterial) {
          material.wireframe = showWireframe;
          material.needsUpdate = true;
        }
      });
    });
  }, [showWireframe, headGlbUrl]);

  useEffect(() => {
    const overlay = overlayGroupRef.current;
    overlay.clear();
    if (!showLandmarks && !showAnchors) return;

    const marker = (
      position: [number, number, number],
      color: number,
      radius: number,
    ) => {
      const sphere = new THREE.Mesh(
        new THREE.SphereGeometry(radius, 12, 12),
        new THREE.MeshBasicMaterial({ color, depthTest: false }),
      );
      sphere.position.set(...position);
      sphere.renderOrder = 10;
      overlay.add(sphere);
    };
    if (showLandmarks) {
      for (const side of ["left", "right"] as const) {
        for (const frame of Object.values(anchors?.ears?.[side]?.landmarks ?? {})) {
          marker(frame.position_xyz, 0xf5c96b, 1.15);
        }
      }
      for (const frame of Object.values(anchors?.nose ?? {})) {
        marker(frame.position_xyz, 0x67e8f9, 1.15);
      }
    }
    if (showAnchors) {
      for (const side of ["left", "right"] as const) {
        for (const frame of Object.values(anchors?.ears?.[side]?.targets ?? {})) {
          marker(frame.position_xyz, 0xff6b6b, 1.45);
        }
      }
      for (const frame of neckChainAnchors) {
        marker(frame.position_xyz, 0xff6b6b, 1.45);
      }
    }
  }, [anchors, neckChainAnchors, showLandmarks, showAnchors]);

  // Camera Presets
  useEffect(() => {
    const camera = cameraRef.current;
    const controls = controlsRef.current;
    if (!(camera instanceof THREE.PerspectiveCamera) || !controls) return;

    frameHeadCamera(camera, controls, headBoundsRef.current, cameraPreset, earSide);
  }, [cameraPreset, earSide]);

  // Option A: Interactive Raycast Landmark Picker
  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!pickLandmarkMode || !onPickPoint || !cameraRef.current || !containerRef.current) return;
    const rect = containerRef.current.getBoundingClientRect();
    const ndc = new THREE.Vector2(
      ((e.clientX - rect.left) / rect.width) * 2 - 1,
      -((e.clientY - rect.top) / rect.height) * 2 + 1
    );
    const raycaster = new THREE.Raycaster();
    raycaster.setFromCamera(ndc, cameraRef.current);
    const skinMeshes: THREE.Mesh[] = [];
    headGroupRef.current.traverse((child) => {
      if (child instanceof THREE.Mesh && child.name === "head_skin") {
        skinMeshes.push(child);
      }
    });
    const hits = raycaster.intersectObjects(skinMeshes, false);
    if (hits.length > 0) {
      const p = hits[0].point;
      onPickPoint([Number(p.x.toFixed(2)), Number(p.y.toFixed(2)), Number(p.z.toFixed(2))]);
    }
  };

  return (
    <div
      ref={containerRef}
      onPointerDown={handlePointerDown}
      style={{
        position: "relative",
        width: "100%",
        height: canvasHeight,
        borderRadius: "12px",
        overflow: "hidden",
        cursor: pickLandmarkMode ? "crosshair" : "grab",
        pointerEvents: "auto",
      }}
    >
        {!headGlbUrl && (
        <div
          style={{
            position: "absolute",
            inset: 0,
            zIndex: 1,
            display: "grid",
            placeItems: "center",
            padding: 24,
            color: "#94a3b8",
            textAlign: "center",
            pointerEvents: "none",
          }}
        >
          Upload a front-facing photo or video to build your 3D head scan.
        </div>
      )}
    </div>
  );
}
