"""Shared pytest fixtures and synthetic dataset builders for unit tests."""

from __future__ import annotations

import matplotlib

# Force non-interactive Agg backend before any test imports pyplot on Windows.
matplotlib.use("Agg")

from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from PIL import Image  # noqa: E402

from src import config  # noqa: E402


def build_synthetic_raw_dir(
    root: Path,
    lesion_ids: tuple[str, str, str] = ("HAM_0000001", "HAM_0000002", ""),
    image_size: tuple[int, int] = (224, 224),
) -> Path:
    """Create a minimal 3-sample raw dataset directory with RGB images, L masks, and labels.csv."""
    rows = []
    specs = [
        ("ISIC_0000001", "MEL", "train", lesion_ids[0], 65, "male", "posterior torso"),
        ("ISIC_0000002", "NV", "val", lesion_ids[1], 30, "female", "lower extremity"),
        ("ISIC_0000003", "BCC", "test", lesion_ids[2], "", "", ""),
    ]
    for image_id, label, split, lesion_id, age, sex, site in specs:
        img_rel = f"images/{split}/{label}/{image_id}.jpg"
        mask_rel = f"masks/{split}/{label}/{image_id}.png"
        img_file = root / img_rel
        mask_file = root / mask_rel
        img_file.parent.mkdir(parents=True, exist_ok=True)
        mask_file.parent.mkdir(parents=True, exist_ok=True)

        Image.new("RGB", image_size, color=(180, 120, 110)).save(img_file, format="JPEG")
        Image.new("L", (224, 224), color=255).save(mask_file, format="PNG")

        rows.append(
            {
                "image": image_id,
                "label": label,
                "split": split,
                "image_path": img_rel,
                "mask_path": mask_rel,
                "lesion_id": lesion_id,
                "age_approx": age,
                "sex": sex,
                "anatom_site_general": site,
            }
        )

    pd.DataFrame(rows, columns=list(config.LABELS_COLUMNS)).to_csv(root / "labels.csv", index=False)
    return root


@pytest.fixture()
def synthetic_expected_splits() -> dict[str, int]:
    """Return split counts matching build_synthetic_raw_dir."""
    return {"train": 1, "val": 1, "test": 1}


@pytest.fixture()
def synthetic_expected_classes() -> dict[str, int]:
    """Return 8-class counts matching build_synthetic_raw_dir."""
    return {cls: (1 if cls in {"MEL", "NV", "BCC"} else 0) for cls in config.CLASS_NAMES}
