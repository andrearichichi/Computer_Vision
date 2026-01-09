"""
Task 3 - Temporal Alignment with MoCap Data

This script aligns RGB triangulated poses (12 FPS) with MoCap ground truth (100 Hz)
using cross-correlation of multiple joint signals.

Frame rate handling:
- RGB video: 12 FPS -> 48 frames = 4.0 seconds
- MoCap: 100 Hz -> 12000 frames = 120 seconds
- Ratio: 100/12 ≈ 8.33 MoCap frames per RGB frame
"""
print(">>> SCRIPT AVVIATO <<<", flush=True)
import sys
import os
print(">>> import sys, os OK <<<", flush=True)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

print(">>> importing numpy... <<<", flush=True)
import numpy as np
print(">>> numpy OK <<<", flush=True)

from datetime import datetime

def timestamp():
    """Return current timestamp string."""
    return datetime.now().strftime('[%H:%M:%S]')

print(">>> importing scipy... <<<", flush=True)
import scipy.io
import scipy.signal
print(">>> scipy OK <<<", flush=True)

import json

print(">>> importing matplotlib... <<<", flush=True)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
print(">>> matplotlib OK <<<", flush=True)

print(">>> importing utils... <<<", flush=True)
from utils.coco_data_loader import COCODataLoader
print(">>> COCODataLoader OK <<<", flush=True)
from utils.camera_calibration import CameraCalibrator
print(">>> CameraCalibrator OK <<<", flush=True)
from utils.pose_triangulation import Triangulator
print(">>> Triangulator OK <<<", flush=True)

print(">>> TUTTI GLI IMPORT COMPLETATI <<<", flush=True)


# Frame rates
VIDEO_FPS = 12.0         # Frame rate of the video/triangulation data
MOCAP_FPS = 100.0        # Frame rate of the MoCap recording


def normalize_signal(arr):
    """Normalize array to zero mean and unit variance."""
    arr = np.array(arr, dtype=float)
    arr = arr - np.nanmean(arr)
    std = np.nanstd(arr)
    return arr / std if std > 1e-6 else arr


def interpolate_nans(arr):
    """Fill NaN values using linear interpolation."""
    arr = arr.copy()
    mask = np.isnan(arr)
    if mask.all():
        return arr
    if mask.any():
        valid = ~mask
        arr[mask] = np.interp(
            np.flatnonzero(mask),
            np.flatnonzero(valid),
            arr[valid]
        )
    return arr


def resample_to_mocap_rate(rgb_signal, rgb_fps, mocap_hz, n_mocap_frames):
    """
    Resample RGB signal (at rgb_fps) to MoCap rate (mocap_hz).
    
    With 48 frames at 12 FPS the span is 4.0 seconds; at 100 Hz this is 400 MoCap frames.
    """
    n_rgb = len(rgb_signal)
    duration_sec = n_rgb / rgb_fps  # Duration in seconds
    n_output = int(duration_sec * mocap_hz)  # Number of MoCap frames needed
    
    # Create time vectors
    rgb_time = np.arange(n_rgb) / rgb_fps
    mocap_time = np.arange(n_output) / mocap_hz
    
    # Interpolate
    resampled = np.interp(mocap_time, rgb_time, rgb_signal)
    return resampled


def compute_sliding_correlation(rgb_signal, mocap_signal, step=1):
    """
    Compute correlation at each position, sliding RGB signal over MoCap.
    
    Returns correlations array and best start position.
    """
    n_rgb = len(rgb_signal)
    n_mocap = len(mocap_signal)
    
    rgb_norm = normalize_signal(rgb_signal)
    
    max_start = n_mocap - n_rgb
    correlations = np.full(max_start, np.nan)
    
    for start in range(0, max_start, step):
        window = mocap_signal[start:start + n_rgb]
        window_norm = normalize_signal(window)
        
        # Skip low-variance windows
        if np.nanstd(window) < 5:
            continue
        
        # Pearson correlation
        valid = ~(np.isnan(rgb_norm) | np.isnan(window_norm))
        if valid.sum() > 10:
            corr = np.corrcoef(rgb_norm[valid], window_norm[valid])[0, 1]
            correlations[start] = corr
    
    # Find best
    best_idx = np.nanargmax(correlations)
    best_corr = correlations[best_idx]
    
    return correlations, best_idx, best_corr


def transform_mocap_to_rgb_axes(mocap_pos):
    """
    Transform MoCap coordinate system to match RGB triangulated coordinates.
    
    MoCap: X/Y horizontal, Z vertical (up)
    RGB: X (large negative ~-8000), Y (small), Z vertical (up)
    
    This applies a rotation/translation to align the two systems.
    For visualization purposes, we normalize both to the same scale.
    """
    # MoCap is already in mm with Z up
    # Just return as-is, the comparison script will handle normalization
    return mocap_pos


def main():
    print(f"{timestamp()} " + "=" * 60, flush=True)
    print(f"{timestamp()} TASK 3 - Temporal Alignment with MoCap Data", flush=True)
    print(f"{timestamp()} VIDEO: {VIDEO_FPS} FPS | MoCap: {MOCAP_FPS} Hz", flush=True)
    print(f"{timestamp()} " + "=" * 60, flush=True)
    
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    # === 1. Load and triangulate RGB poses ===
    print(f"\n{timestamp()} [1/6] Loading and triangulating RGB poses...", flush=True)
    
    print(f"{timestamp()}   Loading COCO annotations...", flush=True)
    loader = COCODataLoader(os.path.join(base_dir, "data/annotations/_annotations_rectified.coco.json"))
    annotations, keypoint_names, skeleton_bones = loader.load()
    print(f"{timestamp()}   Loaded {len(annotations)} annotations", flush=True)
    
    print(f"{timestamp()}   Loading camera calibrations...", flush=True)
    calibrator = CameraCalibrator(os.path.join(base_dir, "data/camera_data"))
    calibrator.load_all_cameras()
    print(f"{timestamp()}   Camera calibrations loaded", flush=True)
    
    triangulator = Triangulator()
    selected_cameras = [2, 8]
    
    frame_ids = sorted(loader.get_frame_ids())
    print(f"{timestamp()}   Triangulating {len(frame_ids)} frames...", flush=True)
    
    triangulated_poses = {}
    for i, frame_id in enumerate(frame_ids):
        if i % 10 == 0:
            print(f"{timestamp()}     Processing frame {i+1}/{len(frame_ids)}...", flush=True)
        cam_ids = [cid for cid in loader.get_camera_ids(frame_id) if cid in selected_cameras]
        if len(cam_ids) < 2:
            continue
        
        keypoints_views = {}
        projection_matrices_views = {}
        for cam_id in cam_ids:
            ann = loader.get_annotation(frame_id, cam_id)
            P = calibrator.get_projection_matrix(cam_id)
            if ann is not None and P is not None:
                keypoints_views[cam_id] = ann['points_2d']
                projection_matrices_views[cam_id] = P
        
        if len(keypoints_views) >= 2:
            triangulated_poses[frame_id] = triangulator.triangulate_pose(
                keypoints_views, projection_matrices_views
            )
    
    rgb_frames = sorted(triangulated_poses.keys())
    n_rgb_frames = len(rgb_frames)
    rgb_duration_sec = n_rgb_frames / VIDEO_FPS
    
    print(f"{timestamp()}   ✓ Triangulated {n_rgb_frames} frames", flush=True)
    print(f"{timestamp()}   ✓ RGB duration: {rgb_duration_sec:.2f} seconds", flush=True)
    
    # === 2. Load MoCap data ===
    print(f"\n{timestamp()} [2/6] Loading MoCap data...", flush=True)
    
    mocap_file = os.path.join(base_dir, "data/mocap_data/mocap_data.mat")
    mat = scipy.io.loadmat(mocap_file, struct_as_record=False, squeeze_me=True)
    
    nick_data = mat['Nick_2']
    mocap_fps = float(nick_data.FrameRate)
    pos = nick_data.Skeletons.PositionData  # Shape: (3, 24, 12000)
    mocap_labels = list(np.asarray(nick_data.Skeletons.SegmentLabels).astype(str))
    
    n_mocap_frames = pos.shape[2]
    mocap_duration_sec = n_mocap_frames / mocap_fps
    
    print(f"{timestamp()}   ✓ MoCap frame rate: {mocap_fps} Hz", flush=True)
    print(f"{timestamp()}   ✓ MoCap frames: {n_mocap_frames}", flush=True)
    print(f"{timestamp()}   ✓ MoCap duration: {mocap_duration_sec:.1f} seconds", flush=True)
    print(f"{timestamp()}   ✓ MoCap joints: {len(mocap_labels)}", flush=True)
    
    # === 3. Extract signals for correlation ===
    print(f"\n{timestamp()} [3/6] Extracting signals for correlation...", flush=True)
    
    # Joint mappings (RGB name -> MoCap name)
    joint_map = {
        'RHand': 'RightHand',
        'LHand': 'LeftHand',
        'Head': 'Head',
        'RAnkle': 'RightFoot',
        'LAnkle': 'LeftFoot',
    }
    
    # Extract RGB signals (heights = Z coordinate)
    rgb_signals = {}
    for rgb_name, mocap_name in joint_map.items():
        if rgb_name in keypoint_names:
            idx = keypoint_names.index(rgb_name)
            rgb_signals[rgb_name] = np.array([
                triangulated_poses[f][idx, 2] for f in rgb_frames
            ])
            rgb_signals[rgb_name] = interpolate_nans(rgb_signals[rgb_name])
    
    # Extract MoCap signals (heights = Z coordinate)
    mocap_signals = {}
    for rgb_name, mocap_name in joint_map.items():
        if mocap_name in mocap_labels:
            idx = mocap_labels.index(mocap_name)
            mocap_signals[rgb_name] = interpolate_nans(pos[2, idx, :])
    
    print(f"{timestamp()}   ✓ Using {len(rgb_signals)} joint signals: {list(rgb_signals.keys())}")
    
    # === 4. Automatic temporal alignment via cross-correlation ===
    print(f"\n{timestamp()} [4/6] Finding optimal temporal alignment...")
    
    # Number of MoCap frames that RGB spans
    n_mocap_for_rgb = int(rgb_duration_sec * mocap_fps)
    print(f"{timestamp()}   VIDEO ({n_rgb_frames} frames @ {VIDEO_FPS}Hz) = {n_mocap_for_rgb} MoCap frames @ {mocap_fps}Hz")
    
    # Resample RGB signals to MoCap rate for correlation
    print(f"{timestamp()}   Resampling RGB signals to MoCap rate...", flush=True)
    
    # Combined correlation across all joints
    max_start = n_mocap_frames - n_mocap_for_rgb
    combined_correlations = np.zeros(max_start)
    joint_correlations = {}
    
    for joint_name in rgb_signals.keys():
        rgb_sig = rgb_signals[joint_name]
        mocap_sig = mocap_signals[joint_name]
        
        # Resample RGB to MoCap rate
        rgb_time = np.arange(len(rgb_sig)) / VIDEO_FPS
        mocap_time_resampled = np.arange(n_mocap_for_rgb) / mocap_fps
        rgb_resampled = np.interp(mocap_time_resampled, rgb_time, rgb_sig)
        
        # Normalize
        rgb_norm = (rgb_resampled - np.mean(rgb_resampled)) / (np.std(rgb_resampled) + 1e-8)
        
        # Compute sliding correlation
        correlations = np.zeros(max_start)
        for start in range(0, max_start, 10):  # Step by 10 for speed
            window = mocap_sig[start:start + n_mocap_for_rgb]
            window_norm = (window - np.mean(window)) / (np.std(window) + 1e-8)
            correlations[start] = np.corrcoef(rgb_norm, window_norm)[0, 1]
        
        joint_correlations[joint_name] = correlations
        combined_correlations += correlations
    
    # Find best start frame
    best_start = np.argmax(combined_correlations)
    # Refine around best start with step=1
    search_range = range(max(0, best_start - 50), min(max_start, best_start + 50))
    refined_correlations = np.zeros(len(search_range))
    
    for i, start in enumerate(search_range):
        total_corr = 0
        for joint_name in rgb_signals.keys():
            rgb_sig = rgb_signals[joint_name]
            mocap_sig = mocap_signals[joint_name]
            
            rgb_time = np.arange(len(rgb_sig)) / VIDEO_FPS
            mocap_time_resampled = np.arange(n_mocap_for_rgb) / mocap_fps
            rgb_resampled = np.interp(mocap_time_resampled, rgb_time, rgb_sig)
            
            rgb_norm = (rgb_resampled - np.mean(rgb_resampled)) / (np.std(rgb_resampled) + 1e-8)
            window = mocap_sig[start:start + n_mocap_for_rgb]
            window_norm = (window - np.mean(window)) / (np.std(window) + 1e-8)
            total_corr += np.corrcoef(rgb_norm, window_norm)[0, 1]
        refined_correlations[i] = total_corr
    
    best_refined_idx = np.argmax(refined_correlations)
    best_start = list(search_range)[best_refined_idx]
    best_corr = refined_correlations[best_refined_idx] / len(rgb_signals)  # Average correlation
    
    # Calculate per-joint correlations at best start
    joint_best_starts = {}
    for joint_name in rgb_signals.keys():
        rgb_sig = rgb_signals[joint_name]
        mocap_sig = mocap_signals[joint_name]
        
        rgb_time = np.arange(len(rgb_sig)) / VIDEO_FPS
        mocap_time_resampled = np.arange(n_mocap_for_rgb) / mocap_fps
        rgb_resampled = np.interp(mocap_time_resampled, rgb_time, rgb_sig)
        
        rgb_norm = (rgb_resampled - np.mean(rgb_resampled)) / (np.std(rgb_resampled) + 1e-8)
        window = mocap_sig[best_start:best_start + n_mocap_for_rgb]
        window_norm = (window - np.mean(window)) / (np.std(window) + 1e-8)
        corr = np.corrcoef(rgb_norm, window_norm)[0, 1]
        joint_best_starts[joint_name] = (best_start, corr)
    
    print(f"\n{timestamp()}   ✓ Automatic alignment found:")
    print(f"{timestamp()}     MoCap start frame: {best_start}")
    print(f"{timestamp()}     MoCap start time: {best_start/mocap_fps:.3f} seconds")
    print(f"{timestamp()}     Average correlation: {best_corr:.4f}")
    
    # === 5. Create frame mapping ===
    print(f"\n{timestamp()} [5/6] Creating frame mapping...")
    
    # For each RGB frame, compute the corresponding MoCap frame
    # RGB frame i is at time t = i / VIDEO_FPS
    # MoCap frame = best_start + t * MOCAP_FPS
    
    frame_mapping = {}
    fps_ratio = mocap_fps / VIDEO_FPS  # 100/12 = 8.333...
    
    for i, rgb_frame in enumerate(rgb_frames):
        # Time of this RGB frame
        rgb_time_sec = i / VIDEO_FPS
        # Corresponding MoCap frame
        mocap_frame = int(best_start + rgb_time_sec * mocap_fps)
        frame_mapping[str(rgb_frame)] = mocap_frame
    
    print(f"{timestamp()}   ✓ Frame rate ratio: {fps_ratio:.4f} MoCap frames per RGB frame")
    print(f"{timestamp()}   ✓ Frame mapping created for {len(frame_mapping)} RGB frames")
    
    # === 6. Save results ===
    print(f"\n{timestamp()} [6/6] Saving results...")
    
    alignment_data = {
        'mocap_start_frame': int(best_start),
        'mocap_end_frame': int(best_start + n_mocap_for_rgb),
        'mocap_time_start_sec': float(best_start / mocap_fps),
        'mocap_time_end_sec': float((best_start + n_mocap_for_rgb) / mocap_fps),
        'video_fps': VIDEO_FPS,
        'mocap_fps': mocap_fps,
        'fps_ratio': fps_ratio,
        'n_rgb_frames': n_rgb_frames,
        'n_mocap_frames_aligned': n_mocap_for_rgb,
        'correlation_score': float(best_corr),
        'per_joint_correlations': {k: float(v[1]) for k, v in joint_best_starts.items()},
        'alignment_method': 'multi-joint cross-correlation (RHand, LHand, Head, feet)',
        'frame_mapping': frame_mapping
    }
    
    output_dir = os.path.join(base_dir, 'outputs', 'task3')
    os.makedirs(output_dir, exist_ok=True)
    
    output_file = os.path.join(output_dir, 'temporal_alignment.json')
    with open(output_file, 'w') as f:
        json.dump(alignment_data, f, indent=2)
    print(f"{timestamp()}   ✓ Saved: {output_file}")
    
    # === Visualization ===
    fig, axes = plt.subplots(3, 1, figsize=(16, 12))
    
    # Extract aligned MoCap segment
    mocap_segment_rhand = mocap_signals['RHand'][best_start:best_start + n_mocap_for_rgb]
    
    # Time axes
    rgb_time_plot = np.arange(n_rgb_frames) / VIDEO_FPS
    mocap_time_plot = np.arange(n_mocap_for_rgb) / mocap_fps
    
    # Plot 1: RightHand height - absolute values
    ax1 = axes[0]
    ax1.plot(rgb_time_plot, rgb_signals['RHand'], 'b-', linewidth=2, label='RGB Triangulated', marker='o', markersize=3)
    ax1.plot(mocap_time_plot, mocap_segment_rhand, 'r-', linewidth=1, alpha=0.8, label='MoCap')
    ax1.set_xlabel('Time (seconds)')
    ax1.set_ylabel('RightHand Z (mm)')
    ax1.set_title(f'Temporal Alignment: RightHand Height\nMoCap start={best_start} ({best_start/mocap_fps:.2f}s), corr={best_corr:.4f}')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Normalized comparison
    ax2 = axes[1]
    ax2.plot(rgb_time_plot, normalize_signal(rgb_signals['RHand']), 'b-', linewidth=2, label='RGB (normalized)', marker='o', markersize=3)
    ax2.plot(mocap_time_plot, normalize_signal(mocap_segment_rhand), 'r-', linewidth=1, alpha=0.8, label='MoCap (normalized)')
    ax2.set_xlabel('Time (seconds)')
    ax2.set_ylabel('Normalized Height')
    ax2.set_title('Normalized Comparison')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Per-joint correlations
    ax3 = axes[2]
    joints = list(joint_best_starts.keys())
    corrs = [joint_best_starts[j][1] for j in joints]
    bars = ax3.bar(joints, corrs, color=['green' if c > 0.5 else 'orange' if c > 0 else 'red' for c in corrs])
    ax3.axhline(y=best_corr, color='black', linestyle='--', label=f'Combined: {best_corr:.3f}')
    ax3.set_ylabel('Correlation')
    ax3.set_title('Per-Joint Correlation Scores')
    ax3.legend()
    ax3.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar, corr in zip(bars, corrs):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
                f'{corr:.3f}', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plot_file = os.path.join(output_dir, 'temporal_alignment.png')
    plt.savefig(plot_file, dpi=150, bbox_inches='tight')
    print(f"{timestamp()}   ✓ Saved: {plot_file}")
    
    # === Summary ===
    print(f"\n{timestamp()} " + "=" * 60)
    print(f"{timestamp()} ALIGNMENT COMPLETE")
    print(f"{timestamp()} " + "=" * 60)
    print(f"\nFrame rates:")
    print(f"  VIDEO: {VIDEO_FPS} FPS")
    print(f"  MoCap: {mocap_fps} Hz")
    print(f"  Ratio: {fps_ratio:.4f} MoCap frames per VIDEO frame")
    print(f"\nTemporal alignment:")
    print(f"  MoCap frames: {best_start} - {best_start + n_mocap_for_rgb}")
    print(f"  MoCap time: {best_start/mocap_fps:.3f}s - {(best_start + n_mocap_for_rgb)/mocap_fps:.3f}s")
    print(f"  Combined correlation: {best_corr:.4f}")
    print(f"\nPer-joint correlations:")
    for name, (start, corr) in sorted(joint_best_starts.items(), key=lambda x: -x[1][1]):
        print(f"  {name:10s}: {corr:.4f}")
    print(f"\nFrame mapping examples:")
    for rgb_f in [1, 12, 24, 36, 48]:
        if str(rgb_f) in frame_mapping:
            mf = frame_mapping[str(rgb_f)]
            rgb_t = (rgb_f - 1) / VIDEO_FPS
            moc_t = mf / mocap_fps
            print(f"  VIDEO frame {rgb_f:2d} (t={rgb_t:.3f}s) -> MoCap frame {mf} (t={moc_t:.3f}s)")


if __name__ == "__main__":
    main()
