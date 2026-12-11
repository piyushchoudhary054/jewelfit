"""Create lightweight local GLB models for nose and neck jewelry."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh


def _material(name: str, color: tuple[int, int, int], metalness: float, roughness: float):
    return trimesh.visual.material.PBRMaterial(
        name=name,
        baseColorFactor=[*color, 255],
        metallicFactor=metalness,
        roughnessFactor=roughness,
    )


def _torus(
    major_radius: float,
    minor_radius: float,
    name: str,
    material: trimesh.visual.material.PBRMaterial,
) -> trimesh.Trimesh:
    mesh = trimesh.creation.torus(
        major_radius=major_radius,
        minor_radius=minor_radius,
        major_sections=18,
        minor_sections=8,
    )
    mesh.visual = trimesh.visual.TextureVisuals(material=material)
    mesh.metadata["name"] = name
    return mesh


def _add_necklace(scene: trimesh.Scene, pendant: bool) -> None:
    gold = _material("18k_yellow_gold", (245, 201, 107), 0.94, 0.18)
    diamond = _material("diamond", (245, 249, 255), 0.0, 0.08)
    link_count = 48
    for index in range(link_count):
        angle = 2.0 * np.pi * index / link_count
        x = 48.0 * np.sin(angle)
        y = 16.0 - 24.0 * np.cos(angle)
        link = _torus(2.0, 0.65, f"gold_chain_link_{index:02d}", gold)
        link.apply_translation([x, y, 0.0])
        scene.add_geometry(link, node_name=f"gold_chain_link_{index:02d}")
    if pendant:
        stem = trimesh.creation.cylinder(radius=0.8, height=8.0, sections=12)
        stem.apply_translation([0.0, -13.0, 0.0])
        stem.visual = trimesh.visual.TextureVisuals(material=gold)
        scene.add_geometry(stem, node_name="gold_pendant_stem")
        medallion = trimesh.creation.icosphere(subdivisions=2, radius=6.0)
        medallion.apply_scale([0.8, 1.0, 0.35])
        medallion.apply_translation([0.0, -22.0, 0.0])
        medallion.visual = trimesh.visual.TextureVisuals(material=gold)
        scene.add_geometry(medallion, node_name="gold_pendant")
        gem = trimesh.creation.icosphere(subdivisions=2, radius=2.3)
        gem.apply_translation([0.0, -22.0, 2.2])
        gem.visual = trimesh.visual.TextureVisuals(material=diamond)
        scene.add_geometry(gem, node_name="gem_pendant")


def generate_procedural_jewelry_asset(name: str, output_path: Path) -> Path:
    """Generate one deterministic nose or necklace GLB without external assets."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    gold = _material("18k_yellow_gold", (245, 201, 107), 0.94, 0.18)
    diamond = _material("diamond", (245, 249, 255), 0.0, 0.08)
    scene = trimesh.Scene()

    if name == "diamond_nose_pin.glb":
        stem = trimesh.creation.cylinder(radius=0.7, height=3.0, sections=12)
        stem.apply_translation([0.0, 0.0, -0.8])
        stem.visual = trimesh.visual.TextureVisuals(material=gold)
        scene.add_geometry(stem, node_name="gold_nose_pin")
        gem = trimesh.creation.icosphere(subdivisions=2, radius=1.6)
        gem.apply_translation([0.0, 0.0, 1.0])
        gem.visual = trimesh.visual.TextureVisuals(material=diamond)
        scene.add_geometry(gem, node_name="gem_nose_pin")
    elif name == "gold_nath_ring.glb":
        ring = _torus(5.5, 0.75, "gold_nath_ring", gold)
        scene.add_geometry(ring, node_name="gold_nath_ring")
        gem = trimesh.creation.icosphere(subdivisions=2, radius=1.4)
        gem.apply_translation([0.0, -5.8, 0.4])
        gem.visual = trimesh.visual.TextureVisuals(material=diamond)
        scene.add_geometry(gem, node_name="gem_nath_drop")
    elif name == "gold_cuban_chain.glb":
        _add_necklace(scene, pendant=False)
    elif name == "pendant_necklace.glb":
        _add_necklace(scene, pendant=True)
    elif name == "gold_rope_chain.glb":
        _add_necklace(scene, pendant=False)
    elif name == "diamond_pendant_chain.glb":
        _add_necklace(scene, pendant=True)
    else:
        raise ValueError(f"Unknown procedural jewelry asset: {name}")

    scene.export(output_path)
    return output_path
