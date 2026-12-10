"use client";

import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import type { HeadPose, MetalFinish } from "@/components/TryOnCanvas";

interface PhotoJewelryOverlayProps {
  jewelryGlbUrl: string | null;
  photoAnchor: [number, number] | null;
  faceWidthNorm: number | null;
  headPose: HeadPose | null | undefined;
  metalFinish: MetalFinish;
  sizeScale: number;
  heightRatio: number;
  onError: (message: string) => void;
}

const METAL_COLORS: Record<MetalFinish, number> = {
  yellow_gold: 0xf5c96b,
  white_gold: 0xe8edf2,
  rose_gold: 0xe8a598,
};

function finishJewelry(root: THREE.Object3D, finish: MetalFinish): void {
  root.traverse((child) => {
    if (!(child instanceof THREE.Mesh)) return;
    child.geometry.computeVertexNormals();
    if (child.name.startsWith("pearl_") || child.name.startsWith("gem_")) {
      child.material = new THREE.MeshPhysicalMaterial({
        color: child.name.startsWith("pearl_") ? 0xfff7ec : 0xffffff,
        metalness: 0,
        roughness: child.name.startsWith("pearl_") ? 0.14 : 0.04,
        clearcoat: 1,
        clearcoatRoughness: 0.025,
        ior: child.name.startsWith("pearl_") ? 1.5 : 2.2,
      });
      return;
    }
    if (!child.name.startsWith("gold_")) return;
    child.material = new THREE.MeshStandardMaterial({
      color: METAL_COLORS[finish],
      metalness: 0.94,
      roughness: 0.18,
    });
  });
}

export default function PhotoJewelryOverlay({
  jewelryGlbUrl,
  photoAnchor,
  faceWidthNorm,
  headPose,
  metalFinish,
  sizeScale,
  heightRatio,
  onError,
}: PhotoJewelryOverlayProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const cameraRef = useRef<THREE.OrthographicCamera | null>(null);
  const rendererRef = useRef<THREE.WebGLRenderer | null>(null);
  const sceneRef = useRef<THREE.Scene | null>(null);
  const jewelryRef = useRef<THREE.Group>(new THREE.Group());
  const modelSpanRef = useRef<number | null>(null);
  const [canvasSize, setCanvasSize] = useState({ width: 0, height: 0 });
  const [modelRevision, setModelRevision] = useState(0);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const scene = new THREE.Scene();
    sceneRef.current = scene;
    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: true,
      preserveDrawingBuffer: true,
    });
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.15;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setClearColor(0x000000, 0);
    container.appendChild(renderer.domElement);
    rendererRef.current = renderer;

    const camera = new THREE.OrthographicCamera(0, 1, 0, 1, 1, 2000);
    camera.position.set(0, 0, 800);
    camera.lookAt(0, 0, 0);
    cameraRef.current = camera;

    const generator = new THREE.PMREMGenerator(renderer);
    const room = new RoomEnvironment();
    const environment = generator.fromScene(room, 0.04).texture;
    scene.environment = environment;
    scene.environmentIntensity = 1;
    generator.dispose();
    room.traverse((child) => {
      if (!(child instanceof THREE.Mesh)) return;
      child.geometry.dispose();
      const materials = Array.isArray(child.material) ? child.material : [child.material];
      materials.forEach((material) => material.dispose());
    });
    scene.add(new THREE.AmbientLight(0xffffff, 1.2));
    const key = new THREE.DirectionalLight(0xfff4df, 2.2);
    key.position.set(-80, 120, 200);
    scene.add(key);
    const fill = new THREE.DirectionalLight(0xdce7ff, 1.0);
    fill.position.set(120, 40, 80);
    scene.add(fill);
    scene.add(jewelryRef.current);

    const updateSize = () => {
      const width = Math.max(container.clientWidth, 1);
      const height = Math.max(container.clientHeight, 1);
      camera.left = 0;
      camera.right = width;
      camera.top = 0;
      camera.bottom = height;
      camera.updateProjectionMatrix();
      renderer.setSize(width, height);
      setCanvasSize((previous) => (
        previous.width === width && previous.height === height
          ? previous
          : { width, height }
      ));
    };
    updateSize();
    const observer = new ResizeObserver(updateSize);
    observer.observe(container);

    let frameId = 0;
    const render = () => {
      frameId = window.requestAnimationFrame(render);
      renderer.render(scene, camera);
    };
    render();

    return () => {
      window.cancelAnimationFrame(frameId);
      observer.disconnect();
      scene.environment = null;
      environment.dispose();
      scene.clear();
      renderer.dispose();
      renderer.domElement.remove();
      rendererRef.current = null;
      cameraRef.current = null;
      sceneRef.current = null;
    };
  }, []);

  useEffect(() => {
    const group = jewelryRef.current;
    group.clear();
    modelSpanRef.current = null;
    if (!jewelryGlbUrl) return;
    let active = true;
    const loader = new GLTFLoader();
    loader.load(
      jewelryGlbUrl,
      (gltf) => {
        if (!active) {
          gltf.scene.traverse((child) => {
            if (child instanceof THREE.Mesh) child.geometry.dispose();
          });
          return;
        }
        finishJewelry(gltf.scene, metalFinish);
        const bounds = new THREE.Box3().setFromObject(gltf.scene);
        const size = bounds.getSize(new THREE.Vector3());
        modelSpanRef.current = Math.max(size.x, size.y, size.z, 1);
        group.add(gltf.scene);
        setModelRevision((revision) => revision + 1);
      },
      undefined,
      () => {
        if (active) onError("Could not load the selected jewelry model for the photo preview.");
      },
    );
    return () => {
      active = false;
      group.traverse((child) => {
        if (child instanceof THREE.Mesh) {
          child.geometry.dispose();
          const materials = Array.isArray(child.material) ? child.material : [child.material];
          materials.forEach((material) => material.dispose());
        }
      });
      group.clear();
    };
  }, [jewelryGlbUrl, metalFinish, onError]);

  useEffect(() => {
    const container = containerRef.current;
    const camera = cameraRef.current;
    const renderer = rendererRef.current;
    const scene = sceneRef.current;
    if (!container || !camera || !renderer || !scene || !canvasSize.width || !canvasSize.height) return;
    const width = canvasSize.width;
    const height = canvasSize.height;
    camera.left = 0;
    camera.right = width;
    camera.top = 0;
    camera.bottom = height;
    camera.updateProjectionMatrix();
    const [u, v] = photoAnchor ?? [0.5, 0.5];
    jewelryRef.current.position.set(u * width, v * height, 0);
    const faceWidthPx = width * Math.max(0, faceWidthNorm ?? 0.32);
    const desiredSpan = THREE.MathUtils.clamp(faceWidthPx * heightRatio, 14, 100) * sizeScale;
    if (modelSpanRef.current) {
      jewelryRef.current.scale.setScalar(desiredSpan / modelSpanRef.current);
    }
    jewelryRef.current.rotation.set(
      THREE.MathUtils.degToRad(headPose?.pitch_deg ?? 0),
      THREE.MathUtils.degToRad(headPose?.yaw_deg ?? 0),
      THREE.MathUtils.degToRad(headPose?.roll_deg ?? 0),
      "YXZ",
    );
    renderer.render(scene, camera);
  }, [photoAnchor, faceWidthNorm, headPose, sizeScale, heightRatio, canvasSize, modelRevision]);

  return (
    <div
      ref={containerRef}
      aria-label="3D jewelry overlay on the after photo"
      style={{
        position: "absolute",
        inset: 0,
        overflow: "hidden",
        filter: "drop-shadow(0 4px 7px rgba(0,0,0,0.38))",
        pointerEvents: "none",
      }}
    >
    </div>
  );
}
