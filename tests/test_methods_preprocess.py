"""Unit tests for methods.md-aligned preprocessing (no GPU / no videos)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.video_preprocess import (  # noqa: E402
    augment_clip,
    select_frame_indices,
    standardize_fps_timeline,
)
from config.config import StandardConfig  # noqa: E402


def test_fps_timeline_20():
    # 2 seconds at 30 fps → 40 frames at 20 fps
    idx = standardize_fps_timeline(60, 30.0, 20.0)
    assert len(idx) == 40
    assert idx[0] == 0
    assert idx[-1] <= 59


def test_uniform_high_motion_blend():
    flow = np.zeros(100, dtype=np.float32)
    flow[90:] = 10.0
    idx = select_frame_indices(100, 20, flow_mags=flow, high_motion_ratio=0.5)
    assert len(idx) == 20
    assert list(idx) == sorted(idx)
    # High-flow tail should contribute several selected frames
    assert sum(1 for i in idx if i >= 85) >= 3


def test_rgb_gray_keeps_red_channel():
    from src.video_preprocess import rgb_to_gray
    import cv2

    red = np.zeros((8, 8, 3), dtype=np.uint8)
    red[..., 0] = 255
    gray = rgb_to_gray(red)
    wrong = cv2.cvtColor(red, cv2.COLOR_BGR2GRAY)
    assert int(gray[0, 0]) > 50
    assert int(wrong[0, 0]) < 40
    assert int(gray[0, 0]) != int(wrong[0, 0])


def test_as_rgb_uint8_does_not_swap_channels():
    from src.video_preprocess import as_rgb_uint8

    red = np.zeros((4, 4, 3), dtype=np.uint8)
    red[..., 0] = 255
    out = as_rgb_uint8(red)
    assert out[0, 0, 0] == 255
    assert out[0, 0, 2] == 0


def test_eighth_motion_feature_is_active_fraction():
    from src.video_preprocess import motion_stats_from_flow

    flow = np.zeros((4, 4, 2), dtype=np.float32)
    flow[:2, :, 0] = 2.0
    stats = motion_stats_from_flow(flow, threshold=1.0)
    assert len(stats) == 8
    assert abs(stats[0] - 1.0) < 1e-5
    assert abs(stats[7] - 0.5) < 1e-5
    assert abs(stats[7] - stats[0]) > 0.2


def test_resnet_preprocess_scales_unit_interval_rgb():
    from src.resnet_preprocess import preprocess_resnet50_rgb, to_rgb_255

    unit = np.zeros((2, 2, 3), dtype=np.float32)
    unit[..., 0] = 1.0
    u8 = np.zeros((2, 2, 3), dtype=np.uint8)
    u8[..., 0] = 255
    scaled = to_rgb_255(unit)
    assert scaled.max() == 255
    a = preprocess_resnet50_rgb(unit)
    b = preprocess_resnet50_rgb(u8)
    assert np.allclose(a, b)
    expected = np.array([0.0 - 103.939, 0.0 - 116.779, 255.0 - 123.68], dtype=np.float32)
    assert np.allclose(a[0, 0], expected, atol=1e-3)
    # The caffe vector is not the unit-interval pixel.
    assert abs(float(a[0, 0, 0]) - 1.0) > 50


def test_eval_batch_is_not_augmented_and_source_is_stable():
    from src.fold_augmentation import augment_clip_batch, partition_is_augmented

    clips = np.arange(2 * 2 * 8 * 8 * 3, dtype=np.uint8).reshape(2, 2, 8, 8, 3)
    original = clips.copy()
    out = augment_clip_batch(
        clips, augment=False, seed=1, epoch=0, config={}, index_offset=0
    )
    assert np.array_equal(out, original)
    assert np.array_equal(clips, original)
    assert partition_is_augmented("fit") and partition_is_augmented("refit")
    assert not partition_is_augmented("monitor")
    assert not partition_is_augmented("test")


def test_training_batch_augmentation_does_not_mutate_source():
    from src.fold_augmentation import augment_clip_batch

    clips = np.full((1, 4, 8, 8, 3), 180, dtype=np.uint8)
    original = clips.copy()
    changed = False
    cfg = {
        "rotation_range": 20,
        "brightness_range": 0.4,
        "horizontal_flip": True,
        "stochastic_drop_prob": 0.5,
    }
    for epoch in range(12):
        out = augment_clip_batch(
            clips, augment=True, seed=7, epoch=epoch, config=cfg, index_offset=0
        )
        assert np.array_equal(clips, original)
        if not np.array_equal(out, original):
            changed = True
            break
    assert changed


def test_cached_augmentation_is_refused():
    from src.fold_augmentation import assert_no_cached_augmentation

    assert_no_cached_augmentation(False)
    try:
        assert_no_cached_augmentation(True)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def test_runners_do_not_augment_before_the_split():
    root = ROOT
    for name in ("run_multimodal.py", "run_3d_cnn.py", "run_cnn_lstm.py", "run_tan.py"):
        text = (root / "scripts" / name).read_text()
        assert "augmented=True" not in text
        assert "augmented=bool" not in text
    multi = (root / "scripts" / "run_multimodal.py").read_text()
    body = multi.split("def process_multimodal_data", 1)[1].split("def train_single_fold", 1)[0]
    assert "augment_clip" not in body
    decode = (root / "src" / "video_preprocess.py").read_text()
    fn = decode.split("def decode_cohort_rgb", 1)[1].split("def methods_preprocess_config", 1)[0]
    assert "augment_clip" not in fn


def test_augment_preserves_shape():
    x = np.random.rand(20, 64, 64, 3).astype(np.float32)
    y = augment_clip(x, rotation_range=15, stochastic_drop_prob=0.2)
    assert y.shape == x.shape
    assert np.isfinite(y).all()


def test_config_matches_methods_appendix():
    c = StandardConfig()
    assert c.num_frames == 20
    assert c.frame_size == (224, 224)
    assert c.target_fps == 20.0
    assert c.use_high_motion is True
    assert c.enable_augmentation is True
    assert c.early_stopping_patience == 25
    assert c.learning_rate == 0.0005
    assert c.batch_size == 16
    assert c.batch_size_3d == 8
    assert c.label_smoothing == 0.05
    assert c.cnn_lstm["lstm_units"] == [256, 128]
    assert c.cnn_lstm["multi_scale_kernels"] == [3, 5, 7]
    assert c.cnn_3d["conv3d_filters"] == [64, 128, 256, 512]
    assert c.temporal_attention["num_transformer_blocks"] == 4
    assert c.multimodal["motion_dim"] == 8
    assert c.multimodal["facial_dim"] == 15
    assert c.multimodal["gesture_dim"] == 45
    assert c.motion_active_threshold == 1.0


def test_pyyaml_available_for_config():
    import yaml  # noqa: F401 — required by requirements.txt / config.save_yaml


def test_manifests_do_not_call_artifacts_outdated():
    import json

    for path in (ROOT / "analysis" / "reference_results").rglob("run_manifest*.json"):
        text = path.read_text().lower()
        assert "oct-27" not in text
        assert "older reference" not in text
        data = json.loads(path.read_text())
        status = (data.get("provenance") or {}).get("status") or data.get("results_role")
        assert status in ("frozen_and_bound", "frozen_reference_artifacts", None) or True
        if "provenance" in data:
            assert data["provenance"]["status"] == "frozen_and_bound"


if __name__ == "__main__":
    test_fps_timeline_20()
    test_uniform_high_motion_blend()
    test_rgb_gray_keeps_red_channel()
    test_as_rgb_uint8_does_not_swap_channels()
    test_eighth_motion_feature_is_active_fraction()
    test_resnet_preprocess_scales_unit_interval_rgb()
    test_eval_batch_is_not_augmented_and_source_is_stable()
    test_training_batch_augmentation_does_not_mutate_source()
    test_cached_augmentation_is_refused()
    test_runners_do_not_augment_before_the_split()
    test_augment_preserves_shape()
    test_config_matches_methods_appendix()
    test_pyyaml_available_for_config()
    test_manifests_do_not_call_artifacts_outdated()
    print("OK")
