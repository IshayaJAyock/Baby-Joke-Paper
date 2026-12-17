"""ImageNet ResNet-50 caffe preprocessing for RGB frames.

Keras ``resnet50.preprocess_input`` expects RGB values in ``[0, 255]``,
converts them to BGR, and subtracts the ImageNet channel means.
Unit-interval ``[0, 1]`` tensors are not a valid input to that transform.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

# caffe mode means, BGR order (keras.applications.resnet50.preprocess_input).
_IMAGENET_MEAN_BGR = np.array([103.939, 116.779, 123.68], dtype=np.float32)


def to_rgb_255(frames: np.ndarray) -> np.ndarray:
    """RGB float in ``[0, 255]``.

    Integer frames are already on that scale. Floating frames with a maximum
    of at most 1.5 are unit-interval RGB and are multiplied by 255.
    """
    x = np.asarray(frames)
    if np.issubdtype(x.dtype, np.integer):
        return x.astype(np.float32)
    xf = x.astype(np.float32, copy=False)
    peak = float(np.max(xf)) if xf.size else 0.0
    if peak <= 1.5:
        xf = xf * 255.0
    return np.asarray(xf, dtype=np.float32)


def preprocess_resnet50_rgb(frames: np.ndarray) -> np.ndarray:
    """RGB in ``[0, 255]`` or unit-interval RGB → caffe BGR mean subtraction.

    Unit-interval floats are scaled by 255 first. The ResNet is never fed
    raw ``[0, 1]`` tensors.
    """
    x255 = to_rgb_255(frames)
    bgr = x255[..., ::-1]
    return bgr - _IMAGENET_MEAN_BGR


class ResNet50FrameEncoder:
    """Frozen ImageNet ResNet-50 pool embeddings, one vector per frame."""

    def __init__(self, frame_size: Tuple[int, int] = (224, 224)):
        import tensorflow as tf

        self.frame_size = (int(frame_size[0]), int(frame_size[1]))
        base = tf.keras.applications.ResNet50(
            weights="imagenet",
            include_top=False,
            input_shape=(*self.frame_size, 3),
            pooling="avg",
        )
        base.trainable = False
        self.model = base

    def embed_clips(self, clips: np.ndarray, batch_size: int = 32) -> np.ndarray:
        """``clips`` ``(B, T, H, W, 3)`` RGB uint8 or unit-interval float → ``(B, T, 2048)``."""
        x = np.asarray(clips)
        if x.ndim != 5 or x.shape[-1] != 3:
            raise ValueError(f"Expected (B,T,H,W,3) RGB clips, got {x.shape}")
        b, t, h, w, c = x.shape
        flat = np.asarray(x).reshape(b * t, h, w, c)
        pre = preprocess_resnet50_rgb(flat)
        feats = self.model.predict(pre, batch_size=int(batch_size), verbose=0)
        feats = np.asarray(feats, dtype=np.float32)
        return feats.reshape(b, t, feats.shape[-1])

    def embed_clip(self, frames: np.ndarray) -> np.ndarray:
        """``(T, H, W, 3)`` → ``(T, 2048)``."""
        return self.embed_clips(np.expand_dims(frames, 0))[0]
