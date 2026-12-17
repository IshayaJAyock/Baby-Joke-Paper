"""
TensorFlow/Keras Multimodal Model Training and Evaluation Script
===================================================================

This script trains and evaluates the Multimodal model with 10-fold cross-validation using pure TensorFlow/Keras.
Optimized for MacBook M3 MPS with no multiprocessing or threading.

Features:
- TensorFlow/Keras implementation
- Optimized for M3 MPS
- No multiprocessing or threading
- Efficient memory usage
- Comprehensive evaluation

Author: Ishaya, Jeremiah Ayock
Date: 2025
"""

import os
import sys
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import warnings
import atexit
import signal
import tensorflow as tf

# Suppress all warnings
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['SKLEARN_THREADING_LAYER'] = 'threading'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
os.environ['NUMBA_NUM_THREADS'] = '1'

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Global cleanup function
def cleanup_resources():
    """Clean up resources to prevent any issues"""
    try:
        # Clear TensorFlow session
        tf.keras.backend.clear_session()
        tf.compat.v1.reset_default_graph()
        
        # Force garbage collection
        import gc
        gc.collect()
        
        logger.info("Resources cleaned up")
        
    except Exception as e:
        logger.warning(f"Cleanup failed: {e}")

# Register cleanup function
atexit.register(cleanup_resources)

# Signal handlers
def signal_handler(signum, frame):
    cleanup_resources()
    sys.exit(0)

signal.signal(signal.SIGINT, signal_handler)
signal.signal(signal.SIGTERM, signal_handler)

def configure_tf_m3():
    """Configure TensorFlow for optimal M3 MPS performance"""
    try:
        # Configure TensorFlow for M3 MPS
        tf.config.optimizer.set_jit(True)
        
        # Only configure threading if not already initialized
        try:
            tf.config.threading.set_inter_op_parallelism_threads(0)
            tf.config.threading.set_intra_op_parallelism_threads(0)
        except RuntimeError:
            # Already initialized, skip threading config
            pass
        
        # Configure memory growth
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            try:
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)
                logger.info("GPU memory growth enabled")
            except RuntimeError as e:
                logger.warning(f"GPU memory growth failed: {e}")
        
        # Set mixed precision policy
        tf.keras.mixed_precision.set_global_policy('mixed_float16')
        logger.info("TensorFlow configured for M3 MPS")
        
    except Exception as e:
        logger.warning(f"TensorFlow configuration failed: {e}")

def load_data(config: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load and prepare data"""
    try:
        logger.info("Loading data...")
        
        # Load metadata
        metadata_path = Path(config['metadata_path'])
        if not metadata_path.exists():
            raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
        
        # Try to read as Excel first, then CSV
        try:
            df = pd.read_excel(metadata_path)
        except Exception:
            df = pd.read_csv(metadata_path)
        logger.info(f"Loaded {len(df)} samples")
        
        # Create video paths and labels from Excel data
        df['video_path'] = 'data/videos/' + df['VideoID']
        
        # Map joke types to numeric labels
        joke_type_mapping = {
            'NomNomNom': 0,
            'Peekaboo': 1,
            'TearingPaper': 2,
            'ThatsNotACat': 3,
            'ThatsNotAHat': 4
        }
        df['label'] = df['JokeType'].map(joke_type_mapping)
        
        config['class_names'] = ['NomNomNom', 'Peekaboo', 'TearingPaper', 'ThatsNotACat', 'ThatsNotAHat']

        # Drop duplicate VideoIDs (keep first), matching the audited cohort (1,404 clips)
        before = len(df)
        df = df.drop_duplicates(subset=['VideoID'], keep='first').reset_index(drop=True)
        if len(df) != before:
            logger.info(f"Dropped {before - len(df)} duplicate VideoID rows -> {len(df)} clips")

        if 'ChildID' not in df.columns:
            raise KeyError('ChildID column required for StratifiedGroupKFold')
        groups = df['ChildID'].astype(str).to_numpy()

        video_paths = np.array(df['video_path'].tolist())
        labels = np.array(df['label'].tolist())

        logger.info(
            f"Data prepared: {len(video_paths)} videos, {len(set(labels))} classes, "
            f"{len(np.unique(groups))} ChildID groups"
        )
        return video_paths, labels, groups
        
    except Exception as e:
        logger.error(f"Data loading failed: {e}")
        raise

from src.cues import (  # noqa: E402
    FacialFeatureExtractor,
    GestureFeatureExtractor,
    MotionFeatureExtractor,
)

def sample_frames(
    video_path: str,
    max_frames: int,
    target_size: tuple = (224, 224),
    target_fps: float = 20.0,
    use_high_motion: bool = True,
) -> Optional[np.ndarray]:
    """Methods-aligned sampling: 20 fps timeline, uniform∪high-motion, 224² RGB."""
    try:
        from src.video_preprocess import sample_video_frames

        frames = sample_video_frames(
            video_path,
            max_frames=max_frames,
            target_size=target_size,
            target_fps=target_fps,
            use_high_motion=use_high_motion,
            to_rgb=True,
            normalize=False,
        )
        if frames is None:
            logger.error(f"No frames from {video_path}")
            return None
        logger.info(f"Sampled {len(frames)} frames from {video_path}")
        return frames
    except Exception as e:
        logger.error(f"Error sampling frames from {video_path}: {str(e)}")
        return None

def process_multimodal_data(
    video_paths: List[str],
    labels: List[int],
    config: Dict[str, Any],
) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray]:
    """Deterministic cue matrix. Does not augment.

    Training must pass RGB clips into cross-validation so augmentation stays
    inside the training batches. This helper is for inspection only.
    """
    try:
        logger.info("Processing multimodal data with motion, facial, and gesture features...")

        labels_arr = np.asarray(labels, dtype=np.int32)
        motion_extractor = MotionFeatureExtractor(
            threshold=float(config.get("motion_active_threshold", 1.0))
        )
        facial_extractor = FacialFeatureExtractor()
        gesture_extractor = GestureFeatureExtractor()

        X_motion: List[np.ndarray] = []
        X_facial: List[np.ndarray] = []
        X_gesture: List[np.ndarray] = []
        keep_indices: List[int] = []

        logger.info(f"Processing {len(video_paths)} videos for multimodal features...")

        for i, video_path in enumerate(video_paths):
            if i % 100 == 0:
                logger.info(f"Processing video {i+1}/{len(video_paths)}")

            try:
                frames = sample_frames(
                    video_path,
                    config["max_frames"],
                    (config.get("frame_height", 224), config.get("frame_width", 224)),
                    target_fps=float(config.get("target_fps", 20.0)),
                    use_high_motion=bool(config.get("use_high_motion", True)),
                )
                if frames is None:
                    logger.warning(f"Skipping (no frames): {video_path}")
                    continue
                # Deterministic cues only. Training batches are augmented later,
                # inside the fold, from the RGB clips — not from this matrix.
                motion_features = motion_extractor.extract(frames)
                facial_features = facial_extractor.extract(frames)
                gesture_features = gesture_extractor.extract(frames)
                if motion_features is None or facial_features is None or gesture_features is None:
                    logger.warning(f"Skipping (cue extract failed): {video_path}")
                    continue

                X_motion.append(motion_features)
                X_facial.append(facial_features)
                X_gesture.append(gesture_features)
                keep_indices.append(i)

            except Exception as e:
                logger.warning(f"Skipping (error) {video_path}: {e}")

        if not keep_indices:
            raise RuntimeError("No videos yielded usable multimodal features")

        keep = np.asarray(keep_indices, dtype=np.int64)
        y = labels_arr[keep]
        X_motion_a = np.asarray(X_motion, dtype=np.float32)
        X_facial_a = np.asarray(X_facial, dtype=np.float32)
        X_gesture_a = np.asarray(X_gesture, dtype=np.float32)

        n_skip = len(video_paths) - len(keep)
        logger.info("Multimodal data processed:")
        logger.info(f"  Kept {len(keep)} / {len(video_paths)} videos (skipped {n_skip})")
        logger.info(f"  Motion features: {X_motion_a.shape}")
        logger.info(f"  Facial features: {X_facial_a.shape}")
        logger.info(f"  Gesture features: {X_gesture_a.shape}")
        logger.info(f"  Labels: {y.shape}")

        return [X_motion_a, X_facial_a, X_gesture_a], y, keep

    except Exception as e:
        logger.error(f"Multimodal data processing failed: {e}")
        raise

def train_single_fold(X_train, y_train, X_val, y_val, fold_dir, config, X_test=None, y_test=None):
    """Nested protocol: selection (fit/monitor) or refit (full outer-train); score OUTER test when provided."""
    try:
        from models.multimodal import Multimodal
        from src.fold_augmentation import eval_inputs, is_rgb_clips, prepare_fold_transform

        if is_rgb_clips(X_train):
            prepare_fold_transform(config, "cues")
        model = Multimodal(config)
        training_results = model.train(
            X_train, y_train, X_val, y_val, fold_dir,
            epochs=config.get('num_epochs', 100),
        )
        eval_X = X_test if X_test is not None else X_val
        eval_y = y_test if y_test is not None else y_val
        eval_X = eval_inputs(eval_X, config)
        eval_results = model.evaluate(eval_X, eval_y)
        results = {**training_results, **eval_results}
        model.clear_session()
        return results
    except Exception as e:
        logger.error(f"Single fold training failed: {e}")
        raise


def _parse_cli_args():
    import argparse
    from models.multimodal import ABLATION_VARIANTS
    p = argparse.ArgumentParser(description="Multi-cue fusion CV (video pipeline)")
    p.add_argument(
        "--ablation",
        type=str,
        default=None,
        help=(
            "Ablation variant: cue_motion|cue_face|cue_hands|concat|"
            "attention_only|gating_only|full. Default = full (gated cross-attn)."
        ),
    )
    p.add_argument(
        "--results-dir",
        type=str,
        default=None,
        help="Override results directory (default: config.results_dir or "
             "outputs/ablation_multicue/<variant> when --ablation is set)",
    )
    p.add_argument(
        "--list-ablations",
        action="store_true",
        help="Print supported ablation variants and exit",
    )
    args = p.parse_args()
    if args.list_ablations:
        print("Supported ablation variants:")
        for v in ABLATION_VARIANTS:
            print(f"  - {v}")
        raise SystemExit(0)
    if args.ablation is not None and args.ablation not in ABLATION_VARIANTS:
        raise SystemExit(
            f"Unknown --ablation={args.ablation!r}. Choose from {ABLATION_VARIANTS}"
        )
    return args


def main():
    """Main function"""
    try:
        cli = _parse_cli_args()
        logger.info("Starting Pure TensorFlow/Keras Multimodal Training")
        
        # Configure TensorFlow
        configure_tf_m3()
        
        # Load configuration from config file
        from config.config import StandardConfig, set_random_seeds
        set_random_seeds()
        from models.multimodal import ABLATION_VARIANTS  # noqa: F401
        std_config = StandardConfig()
        ablation = cli.ablation or "full"
        
        # Configuration
        results_dir = cli.results_dir
        if results_dir is None:
            if cli.ablation is not None:
                results_dir = str(Path("outputs/ablation_multicue") / ablation)
            else:
                results_dir = std_config.results_dir

        config = {
            'metadata_path': std_config.metadata_path,
            'cache_dir': 'data/cache',
            'results_dir': results_dir,
            'max_frames': std_config.num_frames,
            'frame_height': std_config.frame_size[0],
            'frame_width': std_config.frame_size[1],
            'motion_dim': 8,  # Motion features (optical flow)
            'facial_dim': 15,  # Facial features (MediaPipe Face Mesh)
            'gesture_dim': 45,  # Gesture features (MediaPipe Hands)
            'fusion_method': ablation,
            'ablation_variant': ablation,
            'attention_heads': std_config.multimodal['attention_heads'],
            'fusion_units': std_config.multimodal['fusion_units'],
            'dropout_rate': std_config.multimodal['dropout_rate'],
            'learning_rate': std_config.learning_rate,
            'batch_size': std_config.batch_size,
            'target_fps': getattr(std_config, 'target_fps', 20.0),
            'use_high_motion': getattr(std_config, 'use_high_motion', True),
            'high_motion_ratio': getattr(std_config, 'high_motion_ratio', 0.5),
            'enable_augmentation': getattr(std_config, 'enable_augmentation', True),
            'rotation_range': getattr(std_config, 'rotation_range', 15),
            'brightness_range': getattr(std_config, 'brightness_range', 0.2),
            'horizontal_flip': getattr(std_config, 'horizontal_flip', True),
            'stochastic_drop_prob': getattr(std_config, 'stochastic_drop_prob', 0.1),
            'label_smoothing': getattr(std_config, 'label_smoothing', 0.05),
            'adam_beta_1': getattr(std_config, 'adam_beta_1', 0.9),
            'adam_beta_2': getattr(std_config, 'adam_beta_2', 0.999),
            'adam_epsilon': getattr(std_config, 'adam_epsilon', 1e-7),
            'clipnorm': getattr(std_config, 'clipnorm', 1.0),
            'num_epochs': std_config.num_epochs,
            'early_stopping_patience': std_config.early_stopping_patience,
            'early_stopping_start_epoch': getattr(std_config, 'early_stopping_start_epoch', 15),
            'reduce_lr_patience': std_config.reduce_lr_patience,
            'n_splits': std_config.cv_folds,
            'random_state': std_config.cv_random_state,
            'use_group_cv': getattr(std_config, 'use_group_cv', True),
            'num_classes': std_config.num_classes
        }
        Path(config['results_dir']).mkdir(parents=True, exist_ok=True)
        logger.info(f"Ablation variant: {ablation}")
        
        # Load data
        video_paths, labels, groups = load_data(config)
        config['cohort_video_ids'] = [Path(p).stem for p in video_paths]

        # Deterministic RGB clips. Cue extraction and stochastic augmentation
        # happen inside each fold, on training batches only.
        from src.video_preprocess import decode_cohort_rgb
        X, y, keep = decode_cohort_rgb(video_paths.tolist(), labels.tolist(), config)
        groups = np.asarray(groups)[keep]
        config["cohort_video_ids"] = [Path(video_paths[i]).stem for i in keep]
        config["motion_active_threshold"] = getattr(std_config, "motion_active_threshold", 1.0)

        logger.info(f"Dataset processed: clips {getattr(X, 'shape', type(X))}, y {y.shape}, groups={len(groups)}")

        # Create cross-validation framework
        from src.cross_validation import PureTFCrossValidation
        cv_framework = PureTFCrossValidation(config)

        # Run cross-validation
        logger.info("Running cross-validation...")
        results = cv_framework.run_cross_validation(
            model_name=f"Multimodal_{ablation}",
            model_trainer=train_single_fold,
            X=X, y=y, config=config, groups=groups
        )
        
        # Create summary report
        summary_report = cv_framework.create_summary_report(results)
        logger.info(f"\n{summary_report}")
        
        # Save summary report
        summary_file = Path(config['results_dir']) / 'Multimodal_summary.txt'
        with open(summary_file, 'w') as f:
            f.write(summary_report)
        
        logger.info(f"Summary report saved to: {summary_file}")
        
        # Cleanup
        logger.info("Cleaning up resources...")
        cleanup_resources()
        
        logger.info("Training completed successfully!")
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        cleanup_resources()
        raise

if __name__ == "__main__":
    main()
