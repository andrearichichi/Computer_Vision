"""
Task 3a - 3D Triangulation Accuracy vs. MoCap

Compare RGB triangulated 3D skeleton with MoCap ground truth in 3D space.

Pipeline:
1. RGB 2D annotations → Triangulate → 3D poses
2. MoCap 3D poses (synchronized)
3. Normalize: translate hips to origin, scale so hips-to-head = 1
4. Apply Procrustes alignment (Rigid and Similarity)
5. Compute 3D error in normalized units

Output: Errors where hips-to-head distance = 1
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import scipy.io
import json
import csv
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime

from utils.coco_data_loader import COCODataLoader
from utils.camera_calibration import CameraCalibrator
from utils.pose_triangulation import Triangulator

# ——— Configuration ———
VIDEO_FPS = 12.0
MOCAP_FPS = 100.0
FRAME_RATIO = MOCAP_FPS / VIDEO_FPS

# Joint mapping: RGB keypoint name -> MoCap segment name
JOINT_MAPPING = {
    'Head': 'Head',
    'Neck': 'Neck',
    'RShoulder': 'RightArm',
    'LShoulder': 'LeftArm',
    'RElbow': 'RightForeArm',
    'LElbow': 'LeftForeArm',
    'RHand': 'RightHand',
    'LHand': 'LeftHand',
    'RHip': 'RightUpLeg',
    'LHip': 'LeftUpLeg',
    'RKnee': 'RightLeg',
    'LKnee': 'LeftLeg',
    'RAnkle': 'RightFoot',
    'LAnkle': 'LeftFoot',
    'RFoot': 'RightToeBase',
    'LFoot': 'LeftToeBase',
    'Hips': 'Hips',
    'Spine': 'Spine2',
}


def umeyama_alignment(X, Y, with_scale=True):
    """
    Umeyama alignment to find optimal rotation, translation, and scale.
    Aligns X to Y: Y ≈ s * R @ X + t
    
    Args:
        X: Source points (N x 3)
        Y: Target points (N x 3)
        with_scale: If True, also compute optimal scale
    
    Returns:
        s: Scale factor
        R: Rotation matrix (3x3)
        t: Translation vector (3,)
    """
    N, dim = X.shape
    
    # Centroids
    muX = X.mean(axis=0)
    muY = Y.mean(axis=0)
    
    # Center the points
    Xc = X - muX
    Yc = Y - muY
    
    # Covariance matrix
    SXY = (Yc.T @ Xc) / N
    
    # SVD
    U, D, Vt = np.linalg.svd(SXY)
    
    # Handle reflection
    S = np.eye(dim)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[-1, -1] = -1
    
    # Rotation
    R = U @ S @ Vt
    
    # Scale
    if with_scale:
        varX = (Xc ** 2).sum() / N
        s = np.trace(np.diag(D) @ S) / varX
    else:
        s = 1.0
    
    # Translation
    t = muY - s * (R @ muX)
    
    return s, R, t


def apply_transform(points, s, R, t):
    """Apply similarity transformation: Y = s * R @ X + t"""
    return s * (points @ R.T) + t


def normalize_skeleton(points_3d, hips_idx, head_idx):
    """
    Normalize skeleton:
    1. Translate so hips are at origin
    2. Scale so hips-to-head distance = 1
    
    Args:
        points_3d: 3D points (N x 3)
        hips_idx: Index of hips joint
        head_idx: Index of head joint
    
    Returns:
        normalized_points: Normalized 3D points
        scale_factor: The scale factor used
    """
    # Get hips and head positions
    hips_pos = points_3d[hips_idx]
    head_pos = points_3d[head_idx]
    
    # Translate to put hips at origin
    translated = points_3d - hips_pos
    
    # Compute hips-to-head distance
    hips_head_dist = np.linalg.norm(head_pos - hips_pos)
    
    if hips_head_dist < 1e-6:
        return translated, 1.0
    
    # Scale so hips-to-head = 1
    normalized = translated / hips_head_dist
    
    return normalized, hips_head_dist


def extract_mocap_pose(pos, labels, frame_idx):
    """Extract MoCap pose at given frame."""
    pose = np.zeros((len(labels), 3))
    for j in range(len(labels)):
        pose[j, 0] = pos[0, j, frame_idx]
        pose[j, 1] = pos[1, j, frame_idx]
        pose[j, 2] = pos[2, j, frame_idx]
    return pose


def compute_metrics(errors):
    """Compute error metrics."""
    errors = np.array(errors)
    return {
        'count': len(errors),
        'mpjpe': float(np.mean(errors)),
        'mse': float(np.mean(errors**2)),
        'rmse': float(np.sqrt(np.mean(errors**2))),
        'std': float(np.std(errors)),
        'median': float(np.median(errors)),
        'p25': float(np.percentile(errors, 25)),
        'p75': float(np.percentile(errors, 75)),
        'max': float(np.max(errors)),
        'min': float(np.min(errors)),
    }


def create_plots(errors_rigid, errors_similarity, per_joint_errors, output_dir):
    """Create visualization plots."""
    plt.style.use('seaborn-v0_8-whitegrid')
    colors = ['#3498db', '#e74c3c', '#2ecc71', '#9b59b6', '#f39c12']
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Task 3a - RGB 3D vs MoCap 3D (Normalized)', fontsize=16, fontweight='bold', y=1.02)
    
    # Plot 1: Error distribution
    axes[0, 0].hist(errors_rigid, bins=30, alpha=0.7, color=colors[0], label='Rigid (no scale)', edgecolor='white')
    axes[0, 0].hist(errors_similarity, bins=30, alpha=0.7, color=colors[2], label='Similarity (with scale)', edgecolor='white')
    axes[0, 0].axvline(np.mean(errors_rigid), color=colors[0], linestyle='--', linewidth=2)
    axes[0, 0].axvline(np.mean(errors_similarity), color=colors[2], linestyle='--', linewidth=2)
    axes[0, 0].set_xlabel('Error (normalized units)', fontsize=11)
    axes[0, 0].set_ylabel('Frequency', fontsize=11)
    axes[0, 0].set_title('Error Distribution', fontsize=12, fontweight='bold')
    axes[0, 0].legend(fontsize=10)
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Per-joint error
    joint_names = list(per_joint_errors.keys())
    if joint_names:
        joint_errors_sim = [per_joint_errors[j]['similarity'] for j in joint_names]
        sorted_idx = np.argsort(joint_errors_sim)[::-1]
        joint_names_sorted = [joint_names[i] for i in sorted_idx]
        joint_errors_rigid = [per_joint_errors[joint_names_sorted[i]]['rigid'] for i in range(len(joint_names_sorted))]
        joint_errors_sim_sorted = [per_joint_errors[joint_names_sorted[i]]['similarity'] for i in range(len(joint_names_sorted))]
        
        x = np.arange(len(joint_names_sorted))
        width = 0.35
        axes[0, 1].bar(x - width/2, joint_errors_rigid, width, label='Rigid', color=colors[0], alpha=0.8)
        axes[0, 1].bar(x + width/2, joint_errors_sim_sorted, width, label='Similarity', color=colors[2], alpha=0.8)
        axes[0, 1].set_xticks(x)
        axes[0, 1].set_xticklabels(joint_names_sorted, rotation=45, ha='right', fontsize=9)
        axes[0, 1].set_ylabel('Mean Error (normalized)', fontsize=11)
        axes[0, 1].set_title('Per-Joint Error', fontsize=12, fontweight='bold')
        axes[0, 1].legend(fontsize=10)
        axes[0, 1].grid(True, alpha=0.3, axis='y')
    
    # Plot 3: CDF
    sorted_rigid = np.sort(errors_rigid)
    sorted_sim = np.sort(errors_similarity)
    cdf_rigid = np.arange(1, len(sorted_rigid) + 1) / len(sorted_rigid)
    cdf_sim = np.arange(1, len(sorted_sim) + 1) / len(sorted_sim)
    axes[1, 0].plot(sorted_rigid, cdf_rigid, color=colors[0], linewidth=2, label='Rigid')
    axes[1, 0].plot(sorted_sim, cdf_sim, color=colors[2], linewidth=2, label='Similarity')
    axes[1, 0].set_xlabel('Error (normalized units)', fontsize=11)
    axes[1, 0].set_ylabel('Cumulative Probability', fontsize=11)
    axes[1, 0].set_title('Cumulative Distribution', fontsize=12, fontweight='bold')
    axes[1, 0].legend(fontsize=10)
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Summary
    axes[1, 1].axis('off')
    metrics_rigid = compute_metrics(errors_rigid)
    metrics_sim = compute_metrics(errors_similarity)
    
    summary_text = f"""
    ╔══════════════════════════════════════════════════════════════╗
    ║   TASK 3a - RGB 3D vs MoCap 3D (Normalized: hips-head=1)     ║
    ╠══════════════════════════════════════════════════════════════╣
    ║                                                              ║
    ║  Metric              Rigid (no scale)    Similarity (scale)  ║
    ║  ────────────────────────────────────────────────────────    ║
    ║  MPJPE               {metrics_rigid['mpjpe']:8.3f}            {metrics_sim['mpjpe']:8.3f}            ║
    ║  RMSE                {metrics_rigid['rmse']:8.3f}            {metrics_sim['rmse']:8.3f}            ║
    ║  Median              {metrics_rigid['median']:8.3f}            {metrics_sim['median']:8.3f}            ║
    ║  25th Percentile     {metrics_rigid['p25']:8.3f}            {metrics_sim['p25']:8.3f}            ║
    ║  75th Percentile     {metrics_rigid['p75']:8.3f}            {metrics_sim['p75']:8.3f}            ║
    ║  Minimum             {metrics_rigid['min']:8.3f}            {metrics_sim['min']:8.3f}            ║
    ║  Maximum             {metrics_rigid['max']:8.3f}            {metrics_sim['max']:8.3f}            ║
    ╚══════════════════════════════════════════════════════════════╝
    
    Units normalized so hips-to-head distance = 1
    """
    axes[1, 1].text(0.5, 0.5, summary_text, transform=axes[1, 1].transAxes, fontsize=10,
                    verticalalignment='center', horizontalalignment='center',
                    fontfamily='monospace', bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.3))
    
    plt.tight_layout()
    plot_path = os.path.join(output_dir, 'evaluation_3d_vs_mocap_plots.png')
    plt.savefig(plot_path, dpi=200, bbox_inches='tight', facecolor='white')
    print(f"  ✓ Saved: {plot_path}")
    plt.close()


def main():
    print("=" * 70)
    print("TASK 3a - 3D Triangulation Accuracy vs. MoCap")
    print("RGB Triangulated 3D vs MoCap 3D (normalized: hips-to-head = 1)")
    print("=" * 70)
    
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    # === 1. Load temporal alignment ===
    print("\n[1/6] Loading temporal alignment...")
    alignment_file = os.path.join(base_dir, 'outputs', 'task3', 'temporal_alignment.json')
    with open(alignment_file, 'r') as f:
        alignment = json.load(f)
    mocap_start_frame = alignment['mocap_start_frame']
    print(f"  ✓ MoCap start frame: {mocap_start_frame}")
    
    # === 2. Load annotations ===
    print("\n[2/6] Loading RGB annotations...")
    annotations_path = os.path.join(base_dir, 'data', 'annotations', '_annotations_rectified.coco.json')
    loader = COCODataLoader(annotations_path)
    annotations, keypoint_names, _ = loader.load()
    
    # Get indices for hips and head in RGB keypoints
    rgb_hips_idx = keypoint_names.index('Hips')
    rgb_head_idx = keypoint_names.index('Head')
    print(f"  ✓ Hips index: {rgb_hips_idx}, Head index: {rgb_head_idx}")
    
    # === 3. Load camera calibrations ===
    print("\n[3/6] Loading camera calibrations...")
    camera_data_path = os.path.join(base_dir, 'data', 'camera_data')
    calibrator = CameraCalibrator(camera_data_path)
    camera_params = calibrator.load_all_cameras()
    selected_cameras = [2, 8]
    print(f"  ✓ Using cameras: {selected_cameras}")
    
    # === 4. Load MoCap ===
    print("\n[4/6] Loading MoCap data...")
    mocap_path = os.path.join(base_dir, 'data', 'mocap_data', 'mocap_data.mat')
    mat = scipy.io.loadmat(mocap_path, struct_as_record=False, squeeze_me=True)
    nick_data = mat['Nick_2']
    pos = nick_data.Skeletons.PositionData
    mocap_labels = np.asarray(nick_data.Skeletons.SegmentLabels).astype(str).tolist()
    print(f"  ✓ MoCap: {pos.shape[2]} frames, {len(mocap_labels)} joints")
    
    # Get indices for hips and head in MoCap
    mocap_hips_idx = mocap_labels.index('Hips')
    mocap_head_idx = mocap_labels.index('Head')
    print(f"  ✓ MoCap Hips index: {mocap_hips_idx}, Head index: {mocap_head_idx}")
    
    # === 5. Triangulate RGB and compare with MoCap ===
    print("\n[5/6] Triangulating RGB and comparing with MoCap...")
    triangulator = Triangulator()
    frame_ids = sorted(loader.get_frame_ids())
    
    # Collect all matched joint pairs across all frames
    all_rgb_joints = []  # Will store normalized RGB 3D joints
    all_mocap_joints = []  # Will store normalized MoCap 3D joints
    joint_names_matched = []  # Track which joint each pair belongs to
    
    per_joint_rgb = {name: [] for name in JOINT_MAPPING.keys()}
    per_joint_mocap = {name: [] for name in JOINT_MAPPING.keys()}
    
    valid_frames = 0
    
    for frame_id in frame_ids:
        mocap_frame = int(mocap_start_frame + frame_id * FRAME_RATIO)
        if mocap_frame >= pos.shape[2]:
            continue
        
        # Triangulate RGB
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
        
        if len(keypoints_views) < 2:
            continue
        
        rgb_3d = triangulator.triangulate_pose(keypoints_views, projection_matrices_views)
        mocap_3d = extract_mocap_pose(pos, mocap_labels, mocap_frame)
        
        # Check if hips and head are valid for normalization
        if np.isnan(rgb_3d[rgb_hips_idx]).any() or np.isnan(rgb_3d[rgb_head_idx]).any():
            continue
        if np.isnan(mocap_3d[mocap_hips_idx]).any() or np.isnan(mocap_3d[mocap_head_idx]).any():
            continue
        
        # Normalize RGB skeleton
        rgb_normalized, rgb_scale = normalize_skeleton(rgb_3d, rgb_hips_idx, rgb_head_idx)
        
        # Normalize MoCap skeleton
        mocap_normalized, mocap_scale = normalize_skeleton(mocap_3d, mocap_hips_idx, mocap_head_idx)
        
        # Collect matched joints
        for rgb_name, mocap_name in JOINT_MAPPING.items():
            if rgb_name in keypoint_names and mocap_name in mocap_labels:
                rgb_idx = keypoint_names.index(rgb_name)
                mocap_idx = mocap_labels.index(mocap_name)
                
                rgb_pt = rgb_normalized[rgb_idx]
                mocap_pt = mocap_normalized[mocap_idx]
                
                if not np.isnan(rgb_pt).any() and not np.isnan(mocap_pt).any():
                    all_rgb_joints.append(rgb_pt)
                    all_mocap_joints.append(mocap_pt)
                    joint_names_matched.append(rgb_name)
                    per_joint_rgb[rgb_name].append(rgb_pt)
                    per_joint_mocap[rgb_name].append(mocap_pt)
        
        valid_frames += 1
    
    all_rgb_joints = np.array(all_rgb_joints)
    all_mocap_joints = np.array(all_mocap_joints)
    
    print(f"  ✓ Valid frames: {valid_frames}")
    print(f"  ✓ Total joint pairs: {len(all_rgb_joints)}")
    
    # === Procrustes alignment ===
    # Align RGB to MoCap (RGB is the source, MoCap is the target/ground truth)
    s_rigid, R_rigid, t_rigid = umeyama_alignment(all_rgb_joints, all_mocap_joints, with_scale=False)
    s_sim, R_sim, t_sim = umeyama_alignment(all_rgb_joints, all_mocap_joints, with_scale=True)
    
    print(f"  ✓ Similarity scale factor: {s_sim:.6f}")
    
    # Apply alignments
    aligned_rigid = apply_transform(all_rgb_joints, s_rigid, R_rigid, t_rigid)
    aligned_sim = apply_transform(all_rgb_joints, s_sim, R_sim, t_sim)
    
    # Compute 3D errors
    errors_rigid = np.linalg.norm(aligned_rigid - all_mocap_joints, axis=1)
    errors_sim = np.linalg.norm(aligned_sim - all_mocap_joints, axis=1)
    
    # Per-joint errors
    per_joint_errors = {}
    for name in JOINT_MAPPING.keys():
        if len(per_joint_rgb[name]) > 0:
            pts_rgb = np.array(per_joint_rgb[name])
            pts_mocap = np.array(per_joint_mocap[name])
            
            aligned_r = apply_transform(pts_rgb, s_rigid, R_rigid, t_rigid)
            aligned_s = apply_transform(pts_rgb, s_sim, R_sim, t_sim)
            
            per_joint_errors[name] = {
                'rigid': float(np.mean(np.linalg.norm(aligned_r - pts_mocap, axis=1))),
                'similarity': float(np.mean(np.linalg.norm(aligned_s - pts_mocap, axis=1)))
            }
    
    # Compute metrics
    metrics_rigid = compute_metrics(errors_rigid)
    metrics_sim = compute_metrics(errors_sim)
    
    # Print results
    print("\n" + "=" * 70)
    print("RESULTS - 3D Reconstruction Errors (Normalized: hips-to-head = 1)")
    print("=" * 70)
    
    print(f"\n{'Metric':<20} {'Rigid (no scale)':<20} {'Similarity (scale)':<20}")
    print("-" * 60)
    print(f"{'MPJPE':<20} {metrics_rigid['mpjpe']:<20.3f} {metrics_sim['mpjpe']:<20.3f}")
    print(f"{'RMSE':<20} {metrics_rigid['rmse']:<20.3f} {metrics_sim['rmse']:<20.3f}")
    print(f"{'Median':<20} {metrics_rigid['median']:<20.3f} {metrics_sim['median']:<20.3f}")
    print(f"{'25th Percentile':<20} {metrics_rigid['p25']:<20.3f} {metrics_sim['p25']:<20.3f}")
    print(f"{'75th Percentile':<20} {metrics_rigid['p75']:<20.3f} {metrics_sim['p75']:<20.3f}")
    print(f"{'Minimum':<20} {metrics_rigid['min']:<20.3f} {metrics_sim['min']:<20.3f}")
    print(f"{'Maximum':<20} {metrics_rigid['max']:<20.3f} {metrics_sim['max']:<20.3f}")
    
    # === 6. Save results ===
    print("\n[6/6] Saving results...")
    
    output_dir = os.path.join(base_dir, 'outputs', 'task3a')
    os.makedirs(output_dir, exist_ok=True)
    
    # CSV
    csv_path = os.path.join(output_dir, 'evaluation_3d_vs_mocap.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Metric', 'Rigid (no scale)', 'Similarity (with scale)'])
        writer.writerow(['MPJPE', f"{metrics_rigid['mpjpe']:.3f}", f"{metrics_sim['mpjpe']:.3f}"])
        writer.writerow(['RMSE', f"{metrics_rigid['rmse']:.3f}", f"{metrics_sim['rmse']:.3f}"])
        writer.writerow(['Median', f"{metrics_rigid['median']:.3f}", f"{metrics_sim['median']:.3f}"])
        writer.writerow(['25th Percentile', f"{metrics_rigid['p25']:.3f}", f"{metrics_sim['p25']:.3f}"])
        writer.writerow(['75th Percentile', f"{metrics_rigid['p75']:.3f}", f"{metrics_sim['p75']:.3f}"])
        writer.writerow(['Minimum', f"{metrics_rigid['min']:.3f}", f"{metrics_sim['min']:.3f}"])
        writer.writerow(['Maximum', f"{metrics_rigid['max']:.3f}", f"{metrics_sim['max']:.3f}"])
    print(f"  ✓ Saved: {csv_path}")
    
    # JSON
    json_results = {
        'task3a_3d_vs_mocap': {
            'rigid_no_scale': metrics_rigid,
            'similarity_with_scale': metrics_sim,
        },
        'per_joint_errors': per_joint_errors,
        'alignment': {
            'similarity_scale': float(s_sim),
        },
        'metadata': {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'mocap_start_frame': mocap_start_frame,
            'cameras_used': selected_cameras,
            'total_joint_pairs': len(all_rgb_joints),
            'valid_frames': valid_frames,
            'normalization': 'hips-to-head distance = 1'
        }
    }
    
    json_path = os.path.join(output_dir, 'evaluation_3d_vs_mocap.json')
    with open(json_path, 'w') as f:
        json.dump(json_results, f, indent=2)
    print(f"  ✓ Saved: {json_path}")
    
    # Plots
    create_plots(errors_rigid, errors_sim, per_joint_errors, output_dir)
    
    print("\n" + "=" * 70)
    print("EVALUATION COMPLETE")
    print("Units are normalized so that hips-to-head distance = 1")
    print("=" * 70)


if __name__ == "__main__":
    main()
