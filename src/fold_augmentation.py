"""Training-batch augmentation after the ChildID split.

Monitor and test clips stay on the deterministic decode. A single stochastic
transform is never cached and then reused as if it were the original clip.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import numpy as np

from src.video_preprocess import augment_clip

logger = logging.getLogger(__name__)

# Fit and outer-train refit are the only partitions that see augmentation.
PARTITION_AUGMENTS = {
    "fit": True,
    "refit": True,
    "monitor": False,
    "test": False,
}


def assert_no_cached_augmentation(augmented: bool) -> None:
    """Stochastic views are training-batch only and must not be written to cache."""
    if augmented:
        raise ValueError(
            "Refusing to cache a stochastic augmentation. Decode clips once, "
            "split by ChildID, and augment only training batches via src.fold_augmentation."
        )


def partition_is_augmented(name: str) -> bool:
    key = str(name).strip().lower()
    if key not in PARTITION_AUGMENTS:
        raise KeyError(f"Unknown partition {name!r}")
    return bool(PARTITION_AUGMENTS[key])


def is_rgb_clips(X: Any) -> bool:
    return isinstance(X, np.ndarray) and X.ndim == 5 and X.shape[-1] == 3


def augment_clip_batch(
    clips: np.ndarray,
    *,
    augment: bool,
    seed: int,
    epoch: int,
    config: Dict[str, Any],
    index_offset: int = 0,
) -> np.ndarray:
    """Copy-augment a batch. ``augment=False`` returns the deterministic clips."""
    clips = np.asarray(clips)
    if not augment:
        return clips
    out = []
    for i in range(len(clips)):
        rng = np.random.default_rng(
            np.random.SeedSequence([int(seed) & 0x7FFFFFFF, int(epoch), int(index_offset) + int(i)])
        )
        out.append(
            augment_clip(
                clips[i],
                rng=rng,
                rotation_range=float(config.get("rotation_range", 15.0)),
                brightness_delta=float(
                    config.get("brightness_range", config.get("brightness_delta", 0.2))
                ),
                horizontal_flip=bool(config.get("horizontal_flip", True)),
                temporal_jitter=True,
                stochastic_drop_prob=float(config.get("stochastic_drop_prob", 0.1)),
            )
        )
    return np.stack(out, axis=0)


def _concat_parts(parts):
    if isinstance(parts[0], (list, tuple)):
        n = len(parts[0])
        return [np.concatenate([p[k] for p in parts], axis=0) for k in range(n)]
    return np.concatenate(parts, axis=0)


def materialize_model_inputs(clips: np.ndarray, config: Dict[str, Any], batch_size: Optional[int] = None):
    """Deterministic model inputs for a monitor or test partition."""
    transform = config.get("frame_batch_transform")
    if transform is None:
        raise RuntimeError("RGB clips require frame_batch_transform before evaluation")
    bs = int(batch_size or config.get("batch_size", 16))
    parts = []
    for start in range(0, len(clips), bs):
        parts.append(
            transform(
                clips[start : start + bs],
                augment=False,
                seed=0,
                epoch=0,
                index_offset=start,
            )
        )
    return _concat_parts(parts)


def _to_float01(clips: np.ndarray) -> np.ndarray:
    x = np.asarray(clips)
    if np.issubdtype(x.dtype, np.floating):
        peak = float(np.max(x)) if x.size else 0.0
        if peak <= 1.5:
            return x.astype(np.float32, copy=False)
    return np.asarray(x, dtype=np.float32) / 255.0


def attach_rgb_float_transform(config: Dict[str, Any]) -> None:
    """3D-CNN: augment training batches, then scale RGB to ``[0, 1]``."""

    def transform(clips, *, augment, seed, epoch, index_offset=0):
        batch = augment_clip_batch(
            clips,
            augment=augment and bool(config.get("enable_augmentation", True)),
            seed=seed,
            epoch=epoch,
            config=config,
            index_offset=index_offset,
        )
        return _to_float01(batch)

    config["frame_batch_transform"] = transform
    config["representation"] = "rgb_clips_float01"


def attach_resnet_transform(config: Dict[str, Any]) -> None:
    """CNN--BiLSTM and TAN: augment RGB, then ResNet-50 caffe preprocess."""
    from src.resnet_preprocess import ResNet50FrameEncoder

    encoder = ResNet50FrameEncoder(
        frame_size=(
            int(config.get("frame_height", 224)),
            int(config.get("frame_width", 224)),
        )
    )
    predict_batch = int(config.get("resnet_predict_batch", 32))

    def transform(clips, *, augment, seed, epoch, index_offset=0):
        batch = augment_clip_batch(
            clips,
            augment=augment and bool(config.get("enable_augmentation", True)),
            seed=seed,
            epoch=epoch,
            config=config,
            index_offset=index_offset,
        )
        return encoder.embed_clips(batch, batch_size=predict_batch)

    config["frame_batch_transform"] = transform
    config["representation"] = "rgb_clips_resnet50_caffe"


def attach_cue_transform(config: Dict[str, Any], variant: str) -> None:
    """Multi-cue: augment RGB, then extract motion/face/gesture from that batch."""
    from src.cues import CueBundle

    bundle = CueBundle(
        motion_threshold=float(config.get("motion_active_threshold", 1.0))
    )

    def transform(clips, *, augment, seed, epoch, index_offset=0):
        from models.multimodal import Multimodal

        batch = augment_clip_batch(
            clips,
            augment=augment and bool(config.get("enable_augmentation", True)),
            seed=seed,
            epoch=epoch,
            config=config,
            index_offset=index_offset,
        )
        feats = bundle.extract_batch(batch)
        return Multimodal.select_inputs_for_variant(feats, variant)

    config["frame_batch_transform"] = transform
    config["representation"] = "rgb_clips_cues"


def prepare_fold_transform(config: Dict[str, Any], kind: str) -> None:
    if kind == "resnet50":
        attach_resnet_transform(config)
    elif kind == "rgb01":
        attach_rgb_float_transform(config)
    elif kind == "cues":
        attach_cue_transform(config, str(config.get("ablation_variant", "full")))
    else:
        raise ValueError(f"Unknown frame transform kind {kind!r}")


def eval_inputs(X, config: Dict[str, Any]):
    if is_rgb_clips(X):
        return materialize_model_inputs(X, config)
    return X


def fit_model(
    model,
    X_train,
    y_train_cat,
    X_val,
    y_val_cat,
    *,
    config: Dict[str, Any],
    epochs: int,
    callbacks,
    class_weight,
    batch_size: int,
    use_validation: bool,
):
    """Fit ``model``. RGB clips are augmented only on the training side."""
    import tensorflow as tf

    clips = is_rgb_clips(X_train)
    transform = config.get("frame_batch_transform")
    if clips and transform is None:
        raise RuntimeError(
            "RGB clips reached model.fit without a frame transform. "
            "Call prepare_fold_transform() inside the fold trainer."
        )

    if clips and bool(config.get("enable_augmentation", True)):
        seed = int(config.get("random_state", 0)) + int(config.get("fold", 0)) * 1009

        class _AugmentSequence(tf.keras.utils.Sequence):
            def __init__(self):
                self.epoch = 0

            def __len__(self):
                return int(np.ceil(len(X_train) / float(batch_size)))

            def __getitem__(self, idx):
                start = int(idx) * int(batch_size)
                stop = start + int(batch_size)
                xb = transform(
                    X_train[start:stop],
                    augment=True,
                    seed=seed,
                    epoch=self.epoch,
                    index_offset=start,
                )
                return xb, y_train_cat[start:stop]

            def on_epoch_end(self):
                self.epoch += 1

        val = None
        if use_validation and X_val is not None and len(X_val):
            val = (materialize_model_inputs(X_val, config, batch_size), y_val_cat)
        phase = config.get("training_phase", "fit")
        logger.info(
            "Augmenting %s batches only (partition policy %s); "
            "monitor/test clips stay deterministic",
            phase,
            {k: v for k, v in PARTITION_AUGMENTS.items()},
        )
        return model.fit(
            _AugmentSequence(),
            validation_data=val,
            epochs=epochs,
            callbacks=callbacks,
            class_weight=class_weight,
            verbose=1,
            shuffle=True,
            use_multiprocessing=False,
            workers=1,
        )

    if clips:
        X_train = materialize_model_inputs(X_train, config, batch_size)
        if use_validation and X_val is not None and len(np.asarray(X_val)):
            X_val = materialize_model_inputs(X_val, config, batch_size)

    return model.fit(
        X_train,
        y_train_cat,
        validation_data=(X_val, y_val_cat) if use_validation and X_val is not None else None,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        class_weight=class_weight,
        verbose=1,
        use_multiprocessing=False,
        workers=1,
    )
