#!/usr/bin/env python3
"""
Multi-cue fusion ablation (video pipeline)
==========================================

Runs ChildID-grouped 10-fold CV for each ablation variant of the multi-cue model:

  (i)   cues alone   → cue_motion, cue_face, cue_hands
  (ii)  concat       → pool + concat + project
  (iii) attention_only → cross-attn + concat + project (no gate)
  (iv)  gating_only  → pool + concat + gate + project (no cross-attn)
  (v)   full         → cross-attn + concat + gate + project

Usage (from repo root):
  python scripts/run_multimodal_ablation.py
  python scripts/run_multimodal_ablation.py --variants full,concat,gating_only
  python scripts/run_multimodal_ablation.py --max-videos 80   # smoke test

Outputs:
  outputs/ablation_multicue/ablation_summary.csv
  outputs/ablation_multicue/<variant>_cv_results.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("multicue_ablation")

from models.multimodal import ABLATION_VARIANTS  # noqa: E402
from config.config import set_random_seeds  # noqa: E402


VARIANT_META = {
    "cue_motion": {
        "family": "cues_alone",
        "description": "(i) motion cue alone (Farneback 8-d; last dim is active-pixel fraction)",
    },
    "cue_face": {
        "family": "cues_alone",
        "description": "(i) face cue alone (MediaPipe Face Mesh 15-d)",
    },
    "cue_hands": {
        "family": "cues_alone",
        "description": "(i) hands/gesture cue alone (MediaPipe Hands 45-d)",
    },
    "concat": {
        "family": "fusion",
        "description": "(ii) concat: GAP each encoder → concat → project",
    },
    "attention_only": {
        "family": "fusion",
        "description": "(iii) attention only: cross-attn → concat → project (no gate)",
    },
    "gating_only": {
        "family": "fusion",
        "description": "(iv) gating only: GAP → concat → sigmoid gate → project (no attn)",
    },
    "full": {
        "family": "fusion",
        "description": "(v) full: cross-attn → concat → gate → project",
    },
}


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Multi-cue ablation CV (video pipeline)")
    p.add_argument(
        "--variants",
        type=str,
        default=",".join(ABLATION_VARIANTS),
        help=f"Comma-separated variants. Default: all of {ABLATION_VARIANTS}",
    )
    p.add_argument(
        "--results-dir",
        type=str,
        default="outputs/ablation_multicue",
        help="Directory for ablation CSVs / JSON",
    )
    p.add_argument(
        "--feature-cache",
        type=str,
        default="data/cache/rgb_clips_unaugmented_v1.npz",
        help="NPZ cache of deterministic unaugmented RGB clips (not cue features)",
    )
    p.add_argument(
        "--max-videos",
        type=int,
        default=0,
        help="If >0, use only the first N clips after dedup (smoke test)",
    )
    p.add_argument(
        "--n-splits",
        type=int,
        default=0,
        help="Override CV folds (0 = use config.cv_folds, usually 10)",
    )
    p.add_argument(
        "--epochs",
        type=int,
        default=0,
        help="Override epoch cap (0 = use config.num_epochs)",
    )
    p.add_argument(
        "--force-reextract",
        action="store_true",
        help="Ignore feature cache and re-extract from videos",
    )
    return p.parse_args()


def _build_base_config(args: argparse.Namespace) -> Dict[str, Any]:
    from config.config import StandardConfig

    std = StandardConfig()
    cfg = {
        "metadata_path": std.metadata_path,
        "cache_dir": "data/cache",
        "results_dir": args.results_dir,
        "max_frames": std.num_frames,
        "frame_height": std.frame_size[0],
        "frame_width": std.frame_size[1],
        "motion_dim": 8,
        "facial_dim": 15,
        "gesture_dim": 45,
        "fusion_method": "full",
        "attention_heads": std.multimodal["attention_heads"],
        "fusion_units": std.multimodal["fusion_units"],
        "dropout_rate": std.multimodal["dropout_rate"],
        "learning_rate": std.learning_rate,
        "batch_size": std.batch_size,
        "target_fps": getattr(std, "target_fps", 20.0),
        "use_high_motion": getattr(std, "use_high_motion", True),
        "enable_augmentation": getattr(std, "enable_augmentation", True),
        "label_smoothing": getattr(std, "label_smoothing", 0.05),
        "rotation_range": getattr(std, "rotation_range", 15),
        "brightness_range": getattr(std, "brightness_range", 0.2),
        "horizontal_flip": getattr(std, "horizontal_flip", True),
        "stochastic_drop_prob": getattr(std, "stochastic_drop_prob", 0.1),
        "motion_active_threshold": getattr(std, "motion_active_threshold", 1.0),

        "num_epochs": args.epochs or std.num_epochs,
        "early_stopping_patience": std.early_stopping_patience,
        "early_stopping_start_epoch": getattr(std, "early_stopping_start_epoch", 15),
        "reduce_lr_patience": std.reduce_lr_patience,
        "n_splits": args.n_splits or std.cv_folds,
        "random_state": std.cv_random_state,
        "use_group_cv": getattr(std, "use_group_cv", True),
        "num_classes": std.num_classes,
    }
    return cfg


def _load_or_decode_clips(
    config: Dict[str, Any],
    cache_path: Path,
    max_videos: int,
    force_reextract: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return unaugmented RGB clips, y, groups. Cue features are not cached."""
    from scripts.run_multimodal import load_data
    from src.video_preprocess import decode_cohort_rgb

    video_paths, labels, groups = load_data(config)
    if max_videos and max_videos > 0:
        video_paths = video_paths[:max_videos]
        labels = labels[:max_videos]
        groups = groups[:max_videos]
        logger.info(f"Smoke subset: first {len(video_paths)} videos")

    cache_path = Path(cache_path)
    if cache_path.exists() and not force_reextract:
        logger.info(f"Loading cached unaugmented RGB clips from {cache_path}")
        z = np.load(cache_path, allow_pickle=True)
        if "clips" in z.files and int(z["y"].shape[0]) == len(z["clips"]) and z["clips"].ndim == 5:
            if int(z["y"].shape[0]) == len(labels) and np.array_equal(z["y"], labels):
                groups_out = z["groups"] if "groups" in z.files else groups
                config["cohort_video_ids"] = [
                    Path(str(p)).stem for p in z["video_paths"]
                ] if "video_paths" in z.files else [Path(p).stem for p in video_paths]
                return z["clips"], z["y"], np.asarray(groups_out)
        logger.warning("Clip cache is not an unaugmented RGB tensor; decoding again")

    X, y, keep = decode_cohort_rgb(video_paths.tolist(), labels.tolist(), config)
    groups = np.asarray(groups)[keep]
    kept_paths = np.asarray(video_paths)[keep]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        clips=X,
        y=y,
        groups=np.asarray(groups),
        video_paths=kept_paths,
    )
    logger.info(f"Saved unaugmented RGB clip cache → {cache_path}")
    config["cohort_video_ids"] = [Path(str(p)).stem for p in kept_paths]
    return X, y, groups


def _mean_fold_accuracy(results: Dict[str, Any]) -> Tuple[float, float]:
    folds = results.get("fold_results", [])
    accs = [float(f["accuracy"]) for f in folds if "accuracy" in f]
    if not accs:
        return float("nan"), float("nan")
    return float(np.mean(accs)), float(np.std(accs, ddof=1) if len(accs) > 1 else 0.0)


def run_one_variant(
    variant: str,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    base_config: Dict[str, Any],
) -> Dict[str, Any]:
    from scripts.run_multimodal import train_single_fold, configure_tf_m3
    from src.cross_validation import PureTFCrossValidation

    configure_tf_m3()
    cfg = dict(base_config)
    cfg["ablation_variant"] = variant
    cfg["fusion_method"] = variant
    cfg["results_dir"] = str(Path(base_config["results_dir"]) / variant)
    Path(cfg["results_dir"]).mkdir(parents=True, exist_ok=True)

    logger.info("=" * 72)
    logger.info(f"Ablation variant: {variant} — {VARIANT_META[variant]['description']}")
    logger.info("=" * 72)

    cv = PureTFCrossValidation(cfg)
    results = cv.run_cross_validation(
        model_name=f"Multimodal_{variant}",
        model_trainer=train_single_fold,
        X=X,
        y=y,
        config=cfg,
        groups=groups,
    )
    mean_acc, sd_acc = _mean_fold_accuracy(results)
    meta = VARIANT_META[variant]
    row = {
        "variant": variant,
        "family": meta["family"],
        "description": meta["description"],
        "mean_accuracy": mean_acc,
        "sd_accuracy": sd_acc,
        "n_folds": cfg["n_splits"],
        "n_clips": int(len(y)),
        "n_children": int(len(np.unique(groups))),
    }
    # Persist per-variant summary next to CV JSON
    out_dir = Path(base_config["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{variant}_ablation_row.json", "w") as f:
        json.dump(row, f, indent=2)
    return row


def main() -> None:
    set_random_seeds()
    args = _parse_args()
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    for v in variants:
        if v not in ABLATION_VARIANTS:
            raise SystemExit(f"Unknown variant {v!r}. Choose from {ABLATION_VARIANTS}")

    base = _build_base_config(args)
    out_dir = Path(base["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    X, y, groups = _load_or_decode_clips(
        base,
        Path(args.feature_cache),
        max_videos=args.max_videos,
        force_reextract=args.force_reextract,
    )

    rows: List[Dict[str, Any]] = []
    for variant in variants:
        try:
            rows.append(run_one_variant(variant, X, y, groups, base))
        except Exception as e:
            logger.exception(f"Variant {variant} failed: {e}")
            rows.append(
                {
                    "variant": variant,
                    "family": VARIANT_META[variant]["family"],
                    "description": VARIANT_META[variant]["description"],
                    "mean_accuracy": np.nan,
                    "sd_accuracy": np.nan,
                    "n_folds": base["n_splits"],
                    "n_clips": int(len(y)),
                    "n_children": int(len(np.unique(groups))),
                    "error": str(e),
                }
            )

    summary = pd.DataFrame(rows)
    csv_path = out_dir / "ablation_summary.csv"
    summary.to_csv(csv_path, index=False)

    # Manuscript-facing columns (same schema as analysis/fixtures/ablation_summary.schema.csv)
    label = {
        "cue_motion": ("Motion-only (M)", "M", "—"),
        "cue_face": ("Facial-only (F)", "F", "—"),
        "cue_hands": ("Gesture-only (G)", "G", "—"),
        "concat": ("Naïve fusion (Concat)", "M+F+G", "Concat + MLP"),
        "attention_only": ("Cross-modal attention only", "M+F+G", "Attention (no gating)"),
        "gating_only": ("Gating only", "M+F+G", "Scalar gates (no attention)"),
        "full": ("Full multi-cue (Attention + Gating)", "M+F+G", "Attention + gating (final)"),
    }
    pub_rows = []
    for _, r in summary.iterrows():
        v = r["variant"]
        name, cues, fusion = label.get(v, (v, "?", "?"))
        mean = r.get("mean_accuracy", float("nan"))
        sd = r.get("sd_accuracy", float("nan"))
        acc = f"{100*mean:.2f} ± {100*sd:.2f}" if pd.notna(mean) and pd.notna(sd) else "NA"
        pub_rows.append({
            "Variant": name,
            "Cues used": cues,
            "Fusion mechanism": fusion,
            "Accuracy (%) mean±SD": acc,
            "mean_accuracy": mean,
            "sd_accuracy": sd,
        })
    pub = pd.DataFrame(pub_rows)
    pub_path = out_dir / "T13_multicue_ablation.csv"
    pub.to_csv(pub_path, index=False)
    logger.info(f"Ablation summary → {csv_path}")
    logger.info(f"Table-13 schema → {pub_path}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
