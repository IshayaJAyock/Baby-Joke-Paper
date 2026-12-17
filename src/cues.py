"""Handcrafted multi-cue extractors. Input frames are RGB, never BGR."""

from __future__ import annotations

import logging
from typing import List, Optional

import cv2
import mediapipe as mp
import numpy as np
from scipy.spatial import distance

from src.video_preprocess import as_rgb_uint8, motion_stats_from_flow, rgb_to_gray

logger = logging.getLogger(__name__)

_FLOW_PARAMS = dict(
    pyr_scale=0.5,
    levels=3,
    winsize=15,
    iterations=3,
    poly_n=5,
    poly_sigma=1.2,
    flags=0,
)


class MotionFeatureExtractor:
    """Farneback summaries, shape ``(T, 8)``.

    Index 7 is the fraction of pixels whose magnitude exceeds ``threshold``,
    not a second copy of the mean magnitude.
    """

    def __init__(self, threshold: float = 1.0):
        self.threshold = float(threshold)
        self.flow_params = dict(_FLOW_PARAMS)

    def extract(self, frames: np.ndarray) -> Optional[np.ndarray]:
        try:
            motion_features = []
            prev_frame = rgb_to_gray(frames[0])
            for frame in frames[1:]:
                curr_frame = rgb_to_gray(frame)
                flow = cv2.calcOpticalFlowFarneback(
                    prev_frame, curr_frame, None, **self.flow_params
                )
                motion_features.append(
                    motion_stats_from_flow(flow, threshold=self.threshold)
                )
                prev_frame = curr_frame
            motion_features.insert(0, [0.0] * 8)
            return np.asarray(motion_features, dtype=np.float32)
        except Exception as e:
            logger.error(f"Error in motion feature extraction: {e}")
            return None


class FacialFeatureExtractor:
    """MediaPipe Face Mesh summaries, shape ``(T, 15)``. Frames are RGB."""

    def __init__(self):
        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=2,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6,
        )

    def _calculate_eye_aspect_ratio(self, eye_landmarks: np.ndarray) -> float:
        vertical_dist = (
            distance.euclidean(eye_landmarks[1], eye_landmarks[5])
            + distance.euclidean(eye_landmarks[2], eye_landmarks[4])
        ) / 2
        horizontal_dist = distance.euclidean(eye_landmarks[0], eye_landmarks[3])
        return vertical_dist / horizontal_dist if horizontal_dist > 0 else 0.0

    def extract(self, frames: np.ndarray) -> Optional[np.ndarray]:
        try:
            facial_features = []
            for frame in frames:
                frame_rgb = as_rgb_uint8(frame)
                results = self.face_mesh.process(frame_rgb)
                if results.multi_face_landmarks:
                    landmarks = np.array(
                        [[lm.x, lm.y, lm.z] for lm in results.multi_face_landmarks[0].landmark]
                    )
                    left_eye = landmarks[33:38]
                    right_eye = landmarks[133:138]
                    mouth_points = landmarks[0:17]
                    features = [
                        self._calculate_eye_aspect_ratio(left_eye),
                        self._calculate_eye_aspect_ratio(right_eye),
                        distance.euclidean(mouth_points[0], mouth_points[6]),
                        distance.euclidean(landmarks[33], landmarks[133]),
                        np.mean([landmarks[66][1], landmarks[105][1]]),
                        distance.euclidean(landmarks[0], landmarks[17]),
                        distance.euclidean(landmarks[234], landmarks[454]),
                        distance.euclidean(landmarks[10], landmarks[152]),
                        landmarks[4][0],
                        landmarks[4][1],
                        np.arctan2(
                            landmarks[33][1] - landmarks[133][1],
                            landmarks[33][0] - landmarks[133][0],
                        ),
                        np.mean([landmarks[159][2], landmarks[145][2]]),
                        np.mean([landmarks[386][2], landmarks[374][2]]),
                        np.mean([landmarks[13][2], landmarks[14][2]]),
                        distance.euclidean(landmarks[61], landmarks[291]),
                    ]
                else:
                    features = [0.0] * 15
                facial_features.append(features)
            return np.asarray(facial_features, dtype=np.float32)
        except Exception as e:
            logger.error(f"Error in facial feature extraction: {e}")
            return None


class GestureFeatureExtractor:
    """MediaPipe Hands summaries, shape ``(T, 45)``. Frames are RGB."""

    def __init__(self):
        self.hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=4,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def extract(self, frames: np.ndarray) -> Optional[np.ndarray]:
        try:
            gesture_features = []
            for frame in frames:
                frame_rgb = as_rgb_uint8(frame)
                results = self.hands.process(frame_rgb)
                if results.multi_hand_landmarks:
                    hand_landmarks = results.multi_hand_landmarks[0]
                    frame_features: List[float] = []
                    for landmark in hand_landmarks.landmark:
                        frame_features.extend([landmark.x, landmark.y])
                    thumb_tip = np.array([hand_landmarks.landmark[4].x, hand_landmarks.landmark[4].y])
                    index_tip = np.array([hand_landmarks.landmark[8].x, hand_landmarks.landmark[8].y])
                    pinky_tip = np.array([hand_landmarks.landmark[20].x, hand_landmarks.landmark[20].y])
                    wrist = np.array([hand_landmarks.landmark[0].x, hand_landmarks.landmark[0].y])
                    middle_tip = np.array([hand_landmarks.landmark[12].x, hand_landmarks.landmark[12].y])
                    pinch_distance = np.linalg.norm(thumb_tip - index_tip)
                    hand_spread = np.linalg.norm(thumb_tip - pinky_tip)
                    orientation = np.arctan2(middle_tip[1] - wrist[1], middle_tip[0] - wrist[0])
                    frame_features.extend([pinch_distance, hand_spread, orientation])
                else:
                    frame_features = [0.0] * 45
                gesture_features.append(frame_features)
            return np.asarray(gesture_features, dtype=np.float32)
        except Exception as e:
            logger.error(f"Error in gesture feature extraction: {e}")
            return None


class CueBundle:
    """Motion, face, and gesture extractors kept together for one training run."""

    def __init__(self, motion_threshold: float = 1.0):
        self.motion = MotionFeatureExtractor(threshold=motion_threshold)
        self.face = FacialFeatureExtractor()
        self.gesture = GestureFeatureExtractor()

    def extract_clip(self, frames: np.ndarray) -> List[np.ndarray]:
        t = len(frames)
        motion = self.motion.extract(frames)
        face = self.face.extract(frames)
        gesture = self.gesture.extract(frames)
        if motion is None:
            motion = np.zeros((t, 8), dtype=np.float32)
        if face is None:
            face = np.zeros((t, 15), dtype=np.float32)
        if gesture is None:
            gesture = np.zeros((t, 45), dtype=np.float32)
        return [
            np.asarray(motion, dtype=np.float32),
            np.asarray(face, dtype=np.float32),
            np.asarray(gesture, dtype=np.float32),
        ]

    def extract_batch(self, clips: np.ndarray) -> List[np.ndarray]:
        parts = [self.extract_clip(clip) for clip in clips]
        return [
            np.stack([p[0] for p in parts], axis=0),
            np.stack([p[1] for p in parts], axis=0),
            np.stack([p[2] for p in parts], axis=0),
        ]
