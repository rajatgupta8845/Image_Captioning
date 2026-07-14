"""Loader for Visual Genome -> unified caption schema.

Visual Genome is used for dense region-level captions plus optional
scene-graph-aware augmentation (object attributes and pairwise relationships
turned into short synthetic descriptions). This gives the captioning models
exposure to fine-grained, compositional descriptions rather than only
whole-image captions.

Expected layout (official VG release):

    root_dir/
        region_descriptions.json
        image_data.json
        attributes.json          (optional, for attribute augmentation)
        relationships.json       (optional, for relationship augmentation)
        VG_100K/*.jpg
        VG_100K_2/*.jpg
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import pandas as pd

_IMAGE_SUBDIRS = ["VG_100K", "VG_100K_2"]


def _build_image_index(root_dir: Path) -> dict:
    """Map VG numeric image_id -> absolute file path, across both image dirs."""
    index = {}
    for subdir in _IMAGE_SUBDIRS:
        folder = root_dir / subdir
        if not folder.is_dir():
            continue
        for path in folder.glob("*.jpg"):
            index[int(path.stem)] = path
    return index


def load_visual_genome_regions(root_dir: str | Path, max_regions_per_image: Optional[int] = None) -> pd.DataFrame:
    """Load dense region descriptions as (image, caption) pairs.

    Each region's `phrase` becomes one caption tied to the parent image, so a
    single image contributes many short, localized captions -- this is what
    makes Visual Genome useful for grounding beyond whole-image summaries.
    """
    root_dir = Path(root_dir)
    regions_path = root_dir / "region_descriptions.json"
    if not regions_path.exists():
        raise FileNotFoundError(f"Visual Genome region_descriptions.json not found at {regions_path}")

    image_index = _build_image_index(root_dir)
    with open(regions_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    rows = []
    for entry in data:
        image_id = entry["id"] if "id" in entry else entry.get("image_id")
        image_path = image_index.get(image_id)
        if image_path is None:
            continue
        regions = entry.get("regions", [])
        if max_regions_per_image is not None:
            regions = regions[:max_regions_per_image]
        for region in regions:
            phrase = (region.get("phrase") or "").strip()
            if not phrase:
                continue
            rows.append(
                {
                    "image_path": str(image_path),
                    "image_id": f"vg_{image_id}",
                    "caption": phrase,
                    "dataset_name": "visual_genome",
                }
            )

    return pd.DataFrame(rows, columns=["image_path", "image_id", "caption", "dataset_name"])


def load_visual_genome_relationships(root_dir: str | Path, max_per_image: int = 10) -> pd.DataFrame:
    """Synthesize short "subject predicate object" captions from scene-graph
    relationships (e.g. "man riding bicycle"). Optional augmentation on top of
    the region descriptions -- useful for object-relationship-aware training.
    """
    root_dir = Path(root_dir)
    rel_path = root_dir / "relationships.json"
    if not rel_path.exists():
        raise FileNotFoundError(f"Visual Genome relationships.json not found at {rel_path}")

    image_index = _build_image_index(root_dir)
    with open(rel_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    rows = []
    for entry in data:
        image_id = entry["image_id"]
        image_path = image_index.get(image_id)
        if image_path is None:
            continue
        for rel in entry.get("relationships", [])[:max_per_image]:
            subject = _entity_name(rel.get("subject", {}))
            obj = _entity_name(rel.get("object", {}))
            predicate = (rel.get("predicate") or "").strip().lower()
            if not (subject and obj and predicate):
                continue
            caption = f"{subject} {predicate} {obj}".strip()
            rows.append(
                {
                    "image_path": str(image_path),
                    "image_id": f"vg_{image_id}",
                    "caption": caption,
                    "dataset_name": "visual_genome_relationships",
                }
            )

    return pd.DataFrame(rows, columns=["image_path", "image_id", "caption", "dataset_name"])


def _entity_name(entity: dict) -> str:
    if "name" in entity:
        return str(entity["name"]).strip()
    names = entity.get("names")
    if names:
        return str(names[0]).strip()
    return ""


def load_visual_genome(
    root_dir: str | Path,
    include_relationships: bool = False,
    max_regions_per_image: Optional[int] = None,
) -> pd.DataFrame:
    """Combined VG loader: region descriptions, optionally plus relationship captions."""
    frames = [load_visual_genome_regions(root_dir, max_regions_per_image)]
    if include_relationships:
        frames.append(load_visual_genome_relationships(root_dir))
    return pd.concat(frames, ignore_index=True)
