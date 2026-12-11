"use client";

import { useEffect, useState } from "react";
import * as THREE from "three";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import type { MetalFinish } from "@/components/TryOnCanvas";

const METAL_COLORS: Record<MetalFinish, number> = {
  yellow_gold: 0xf5c96b,
  "22k_yellow_gold": 0xfcca52,
  "18k_yellow_gold": 0xf5c96b,
  white_gold: 0xe8edf2,
  rose_gold: 0xe8a598,
  "18k_rose_gold": 0xe8a598,
};

let thumbnailRenderer: THREE.WebGLRenderer | null = null;
let thumbnailEnvironment: THREE.Texture | null = null;
let renderQueue: Promise<void> = Promise.resolve();

function getThumbnailRenderer(): THREE.WebGLRenderer {
  if (thumbnailRenderer) return thumbnailRenderer;
  const renderer = new THREE.WebGLRenderer({
    canvas: document.createElement("canvas"),
    antialias: true,
    alpha: true,
    preserveDrawingBuffer: true,
  });
  renderer.setSize(256, 200);
  renderer.setPixelRatio(1);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.1;
  renderer.setClearColor(0x000000, 0);

  const generator = new THREE.PMREMGenerator(renderer);
  const room = new RoomEnvironment();
  thumbnailEnvironment = generator.fromScene(room, 0.04).texture;
  generator.dispose();
  room.traverse((child) => {
    if (!(child instanceof THREE.Mesh)) return;
    child.geometry.dispose();
    const materials = Array.isArray(child.material) ? child.material : [child.material];
    materials.forEach((material) => material.dispose());
  });
  thumbnailRenderer = renderer;
  return renderer;
}

function applyFinish(root: THREE.Object3D, finish: MetalFinish): void {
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
    } else if (child.name.startsWith("gold_")) {
      child.material = new THREE.MeshStandardMaterial({
        color: METAL_COLORS[finish],
        metalness: 0.94,
        roughness: 0.18,
      });
    }
  });
}

export async function renderJewelryThumbnail(
  url: string,
  finish: MetalFinish,
): Promise<string> {
  const gltf = await new GLTFLoader().loadAsync(url);
  const render = renderQueue.then(() => {
    const renderer = getThumbnailRenderer();
    const scene = new THREE.Scene();
    scene.environment = thumbnailEnvironment;
    scene.environmentIntensity = 1;
    scene.add(new THREE.AmbientLight(0xffffff, 1.1));
    const key = new THREE.DirectionalLight(0xfff4df, 2.0);
    key.position.set(-5, 8, 12);
    scene.add(key);
    const fill = new THREE.DirectionalLight(0xdce7ff, 1.0);
    fill.position.set(7, 3, 5);
    scene.add(fill);

    const root = gltf.scene;
    applyFinish(root, finish);
    const bounds = new THREE.Box3().setFromObject(root);
    const center = bounds.getCenter(new THREE.Vector3());
    const sphere = bounds.getBoundingSphere(new THREE.Sphere());
    root.position.sub(center);
    scene.add(root);
    const camera = new THREE.PerspectiveCamera(28, 256 / 200, 0.1, 2000);
    const distance = Math.max(sphere.radius / Math.sin(THREE.MathUtils.degToRad(camera.fov / 2)) * 1.15, 30);
    camera.position.set(distance * 0.18, distance * 0.12, distance);
    camera.lookAt(0, 0, 0);
    renderer.render(scene, camera);
    const image = renderer.domElement.toDataURL("image/png");

    root.traverse((child) => {
      if (!(child instanceof THREE.Mesh)) return;
      child.geometry.dispose();
      const materials = Array.isArray(child.material) ? child.material : [child.material];
      materials.forEach((material) => {
        material.dispose();
      });
    });
    scene.clear();
    return image;
  });
  renderQueue = render.then(() => undefined, () => undefined);
  return render;
}

interface JewelryThumbnailProps {
  url: string;
  finish: MetalFinish;
  name: string;
}

export default function JewelryThumbnail({ url, finish, name }: JewelryThumbnailProps) {
  const [image, setImage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    setImage(null);
    setError(null);
    renderJewelryThumbnail(url, finish)
      .then((preview) => {
        if (active) setImage(preview);
      })
      .catch(() => {
        if (active) setError("Preview unavailable");
      });
    return () => {
      active = false;
    };
  }, [url, finish]);

  if (error) {
    return <span role="alert" style={{ color: "#fca5a5", fontSize: 10 }}>{error}</span>;
  }
  return image
    ? <img src={image} alt={`${name} studio thumbnail`} style={{ width: "100%", height: 74, objectFit: "contain" }} />
    : <span aria-label={`Rendering ${name} thumbnail`} style={{ color: "#aab2bf", fontSize: 10 }}>Rendering…</span>;
}
