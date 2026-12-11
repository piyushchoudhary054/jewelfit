"use client";

import React, { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import type { AnchorFrame, AttachmentTarget, EarAnchorsResponse } from "@/lib/api";

export type MetalFinish =
  | "yellow_gold"
  | "22k_yellow_gold"
  | "18k_yellow_gold"
  | "white_gold"
  | "rose_gold"
  | "18k_rose_gold";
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
  "22k_yellow_gold": { color: 0xfcca52, metalness: 0.96, roughness: 0.16 },
  "18k_yellow_gold": { color: 0xf5c96b, metalness: 0.94, roughness: 0.18 },
  white_gold: { color: 0xe8edf2, metalness: 0.96, roughness: 0.14 },
  rose_gold: { color: 0xe8a598, metalness: 0.93, roughness: 0.2 },
  "18k_rose_gold": { color: 0xe8a598, metalness: 0.93, roughness: 0.2 },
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
  const [jewelryLoadTick, setJewelryLoadTick] = useState(0);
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
    scene.background = new THREE.Color(0xf4f1ec);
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
    renderer.setClearColor(0xf4f1ec, 1);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.domElement.style.display = "block";
    renderer.domElement.style.width = "100%";
    renderer.domElement.style.height = "100%";
    renderer.setSize(width, height, false);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 0.92;
    container.appendChild(renderer.domElement);

    const pmremGenerator = new THREE.PMREMGenerator(renderer);
    const roomEnvironment = new RoomEnvironment();
    const environmentTexture = pmremGenerator.fromScene(roomEnvironment, 0.04).texture;
    scene.environment = environmentTexture;
    scene.environmentIntensity = 0.9;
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
    scene.add(new THREE.AmbientLight(0xffffff, 0.42));
    scene.add(new THREE.HemisphereLight(0xfff7ed, 0xb99e88, 0.68));
    const key = new THREE.DirectionalLight(0xfff5e8, 1.15);
    key.position.set(160, 220, 240);
    scene.add(key);
    const fill = new THREE.DirectionalLight(0xf2f6ff, 0.72);
    fill.position.set(180, 80, 120);
    scene.add(fill);
    const rim = new THREE.DirectionalLight(0xc8dcff, 0.62);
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
        const meshName = child.name.toLowerCase();
        const materials = Array.isArray(child.material) ? child.material : [child.material];
        materials.forEach((material) => {
          if (material instanceof THREE.MeshStandardMaterial) {
            const matName = material.name.toLowerCase();
            if (material.map) {
              material.map.colorSpace = THREE.SRGBColorSpace;
              material.map.needsUpdate = true;
            }
            if (
              meshName.includes("head_skin")
              || matName.includes("head_skin")
            ) {
              material.envMapIntensity = 0.15;
              material.roughness = 0.82;
            }
            if (
              meshName.includes("hair")
              || matName.includes("hair")
              || meshName.includes("eyeball")
              || matName.includes("eyeball")
              || meshName.includes("sclera")
              || meshName.includes("iris")
              || meshName.includes("pupil")
            ) {
              material.envMapIntensity = 0.14;
              if (meshName.includes("hair") || matName.includes("hair")) {
                material.roughness = 0.68;
                material.metalness = 0.0;
              }
              if (meshName.includes("eyeball") || matName.includes("eyeball")) {
                material.roughness = 0.45;
                material.metalness = 0.0;
              }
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
      setJewelryLoadTick((tick) => tick + 1);
    }, undefined, () => {
      onError?.("Could not load the selected jewelry model.");
    });
  }, [jewelryGlbUrl, metalFinish, defaultScaleMm, onError]);

  // Align jewelry using category-specific surface attachment strategies + user fine-tune nudges
  useEffect(() => {
    const group = jewelryGroupRef.current;
    if (!anchor) return;
    const [px, py, pz] = anchor.position_xyz;
    const normal = new THREE.Vector3(...anchor.normal_xyz).normalize();
    const rawUp = new THREE.Vector3(...anchor.up_xyz).normalize();
    const baseScale = jewelryBaseScaleRef.current * jewelryScale;
    const bounds = jewelryBoundsRef.current;
    const assetSize = bounds?.getSize(new THREE.Vector3()) ?? new THREE.Vector3(10, 10, 4);

    // 1. Necklaces & Pendants: drape symmetrically along neckChainAnchors collar curve
    if (anchorTarget === "neck_chain_curve" && neckChainAnchors.length > 0) {
      const xs = neckChainAnchors.map((frame) => frame.position_xyz[0]);
      const ys = neckChainAnchors.map((frame) => frame.position_xyz[1]);
      const zs = neckChainAnchors.map((frame) => frame.position_xyz[2]);
      const curveWidth = Math.max(...xs) - Math.min(...xs);
      const curveDepth = Math.max(...zs) - Math.min(...zs);
      const centerX = (Math.max(...xs) + Math.min(...xs)) * 0.5;
      const centerY = ys.reduce((acc, val) => acc + val, 0) / ys.length;
      const centerZ = (Math.max(...zs) + Math.min(...zs)) * 0.5;

      // Chain ring spans from front throat (~maxY - 53.2) to nape (maxY); ignore lower pendant drop when sizing collar loop
      const maxLocalY = bounds?.max.y ?? 42.61;
      const localRingDepth = Math.min(assetSize.y, 53.22);
      const ringCenterLocalY = maxLocalY - localRingDepth * 0.5;
      const scaleX = jewelryScale * (curveWidth * 1.08) / Math.max(assetSize.x, 1e-6);
      const scaleY = jewelryScale * (curveDepth * 1.08) / Math.max(localRingDepth, 1e-6);
      const rxRad = -THREE.MathUtils.degToRad(78);
      group.scale.set(scaleX, scaleY, scaleX);
      group.quaternion.setFromEuler(new THREE.Euler(rxRad, 0, 0));

      // Compensate for local ringCenterLocalY rotation so ring center lands directly on neckChainAnchors centroid
      const rotatedOffsetY = ringCenterLocalY * scaleY * Math.cos(rxRad);
      const rotatedOffsetZ = ringCenterLocalY * scaleY * Math.sin(rxRad);
      group.position.set(
        centerX + offsetMm[0] - rotatedOffsetY * 0.0,
        centerY + offsetMm[1] + 2.0 - rotatedOffsetY,
        centerZ + offsetMm[2] + 3.0 - rotatedOffsetZ,
      );
      return;
    }

    // 2. Nose Rings (septum/nath): hang hoop downward/outward so upper ring clasp meets piercing
    if (anchorTarget === "nose_septum") {
      const right = new THREE.Vector3().crossVectors(rawUp, normal).normalize();
      const orthoUp = new THREE.Vector3().crossVectors(normal, right).normalize();
      const rotMat = new THREE.Matrix4().makeBasis(right, orthoUp, normal);
      group.scale.setScalar(baseScale);
      group.quaternion.setFromRotationMatrix(rotMat);

      const topOffsetMm = Math.max(bounds?.max.y ?? 5.5, 0) * baseScale * 0.62;
      const pushOutMm = 0.6 + Math.max(bounds?.max.z ?? 1.5, 0) * baseScale * 0.25;
      const placed = new THREE.Vector3(px, py, pz)
        .addScaledVector(orthoUp, -topOffsetMm)
        .addScaledVector(normal, pushOutMm);
      group.position.set(
        placed.x + offsetMm[0],
        placed.y + offsetMm[1],
        placed.z + offsetMm[2],
      );
      return;
    }

    // 3. Nose Pins: seat bezel cleanly proud of nostril ala surface while stem stays inside
    if (anchorTarget === "nose_pin_left" || anchorTarget === "nose_pin_right") {
      const right = new THREE.Vector3().crossVectors(rawUp, normal).normalize();
      const orthoUp = new THREE.Vector3().crossVectors(normal, right).normalize();
      const rotMat = new THREE.Matrix4().makeBasis(right, orthoUp, normal);
      group.scale.setScalar(baseScale);
      group.quaternion.setFromRotationMatrix(rotMat);

      const placed = new THREE.Vector3(px, py, pz).addScaledVector(normal, 0.55);
      group.position.set(
        placed.x + offsetMm[0],
        placed.y + offsetMm[1],
        placed.z + offsetMm[2],
      );
      return;
    }

    // 4. Earrings (lobe, helix): gravity-stabilized vertical axis for hanging drops
    const gravityUp = new THREE.Vector3(0, 1, 0);
    const chosenUp = anchorTarget === "lobe"
      ? rawUp.clone().lerp(gravityUp, 0.72).normalize()
      : rawUp.clone();
    const right = new THREE.Vector3().crossVectors(chosenUp, normal);
    if (right.lengthSq() < 1e-6) {
      right.set(1, 0, 0);
    }
    right.normalize();
    const orthoUp = new THREE.Vector3().crossVectors(normal, right).normalize();
    const rotMat = new THREE.Matrix4().makeBasis(right, orthoUp, normal);
    group.scale.setScalar(baseScale);
    group.quaternion.setFromRotationMatrix(rotMat);

    // Keep decorative bell/stud clear of outer ear skin while post stays anchored
    const outwardClearanceMm = anchorTarget === "helix" ? 0.55 : 0.45;
    const placed = new THREE.Vector3(px, py, pz).addScaledVector(normal, outwardClearanceMm);
    group.position.set(
      placed.x + offsetMm[0],
      placed.y + offsetMm[1],
      placed.z + offsetMm[2],
    );
  }, [anchor, anchorTarget, earSide, jewelryScale, neckChainAnchors, offsetMm, jewelryLoadTick]);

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
    const displayLandmarks = showLandmarks || pickLandmarkMode;
    const displayAnchors = showAnchors || pickLandmarkMode;
    if (!displayLandmarks && !displayAnchors) return;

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
    if (displayLandmarks) {
      for (const side of ["left", "right"] as const) {
        for (const frame of Object.values(anchors?.ears?.[side]?.landmarks ?? {})) {
          marker(frame.position_xyz, 0xf5c96b, 1.15);
        }
      }
      for (const frame of Object.values(anchors?.nose ?? {})) {
        marker(frame.position_xyz, 0x67e8f9, 1.15);
      }
    }
    if (displayAnchors) {
      for (const side of ["left", "right"] as const) {
        for (const frame of Object.values(anchors?.ears?.[side]?.targets ?? {})) {
          marker(frame.position_xyz, 0xff6b6b, 1.45);
        }
      }
      for (const frame of neckChainAnchors) {
        marker(frame.position_xyz, 0xff6b6b, 1.45);
      }
    }
  }, [anchors, neckChainAnchors, showLandmarks, showAnchors, pickLandmarkMode]);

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
