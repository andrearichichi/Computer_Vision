"""
Task 3a - MoCap vs Annotations Accuracy Evaluation

Compare MoCap 3D skeleton (reprojected to 2D) with RGB 2D annotations.

Pipeline:
1. Load MoCap 3D poses
2. Apply 3D Procrustes to align MoCap to camera coordinate system (using triangulated RGB as reference)
3. Reproject aligned MoCap 3D to 2D
4. Apply 2D Procrustes alignment (Rigid and Similarity)
5. Compute error vs ground truth 2D annotations

Output metrics in pixels.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import scipy.io
import json
import csv
import cv2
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
    """Umeyama alignment (works for 2D or 3D)."""
    N, dim = X.shape
    muX, muY = X.mean(axis=0), Y.mean(axis=0)
    Xc, Yc = X - muX, Y - muY
    SXY = (Yc.T @ Xc) / N
    U, Dv, Vt = np.linalg.svd(SXY)
    S_mat = np.eye(dim)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S_mat[-1, -1] = -1
    R = U @ S_mat @ Vt
    if with_scale:
        varX = (Xc**2).sum() / N
        s = np.trace(np.diag(Dv) @ S_mat) / varX
    else:
        s = 1.0
    t = muY - s * (R @ muX)
    return s, R, t


def apply_transform(points, s, R, t):
    """Apply transformation."""
    return (s * (R @ points.T).T) + t


def extract_mocap_pose(pos, labels, frame_idx):
    """Extract MoCap pose at given frame."""
    pose = np.zeros((len(labels), 3))
    for j in range(len(labels)):
        pose[j, 0] = pos[0, j, frame_idx]
        pose[j, 1] = pos[1, j, frame_idx]
        pose[j, 2] = pos[2, j, frame_idx]
    return pose


def reproject_3d_to_2d(points_3d, cam_id, camera_params):
    """Reproject 3D points to 2D."""
    if cam_id not in camera_params:
        return np.full((points_3d.shape[0], 2), np.nan)
    
    calib = camera_params[cam_id]
    rvec = calib['rotation_vector']
    tvec = calib['translation_vector']
    K = calib['camera_matrix']
    # Use zero distortion for rectified images (distortion already removed)
    dist = np.zeros(5)
    
    valid_mask = ~np.isnan(points_3d).any(axis=1)
    result = np.full((points_3d.shape[0], 2), np.nan)
    
    if np.any(valid_mask):
        pts_valid = points_3d[valid_mask]
        reproj, _ = cv2.projectPoints(pts_valid, rvec, tvec, K, dist)
        result[valid_mask] = reproj.squeeze(axis=1)
    
    return result


def compute_metrics(errors):
    """Compute error metrics."""
    errors = np.array(errors)
    return {
        'count': len(errors),
        'mpjpe': np.mean(errors),
        'mse': np.mean(errors**2),
        'rmse': np.sqrt(np.mean(errors**2)),
        'std': np.std(errors),
        'median': np.median(errors),
        'p25': np.percentile(errors, 25),
        'p75': np.percentile(errors, 75),
        'max': np.max(errors),
        'min': np.min(errors),
    }


def create_plots(errors_rigid, errors_similarity, per_joint_errors, output_dir):
    """Create visualization plots."""
    plt.style.use('seaborn-v0_8-whitegrid')
    colors = ['#3498db', '#e74c3c', '#2ecc71', '#9b59b6', '#f39c12']
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Task 3a - MoCap vs Annotations Accuracy', fontsize=16, fontweight='bold', y=1.02)
    
    # Plot 1: Error distribution
    axes[0, 0].hist(errors_rigid, bins=30, alpha=0.7, color=colors[0], label='Rigid (no scale)', edgecolor='white')
    axes[0, 0].hist(errors_similarity, bins=30, alpha=0.7, color=colors[2], label='Similarity (with scale)', edgecolor='white')
    axes[0, 0].axvline(np.mean(errors_rigid), color=colors[0], linestyle='--', linewidth=2)
    axes[0, 0].axvline(np.mean(errors_similarity), color=colors[2], linestyle='--', linewidth=2)
    axes[0, 0].set_xlabel('Error (pixels)', fontsize=11)
    axes[0, 0].set_ylabel('Frequency', fontsize=11)
    axes[0, 0].set_title('Error Distribution', fontsize=12, fontweight='bold')
    axes[0, 0].legend(fontsize=10)
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Per-joint error
    joint_names = list(per_joint_errors.keys())
    joint_errors_sim = [per_joint_errors[j]['similarity'] for j in joint_names]
    sorted_idx = np.argsort(joint_errors_sim)[::-1]
    joint_names = [joint_names[i] for i in sorted_idx]
    joint_errors_rigid = [per_joint_errors[joint_names[i]]['rigid'] for i in range(len(joint_names))]
    joint_errors_sim = [per_joint_errors[joint_names[i]]['similarity'] for i in range(len(joint_names))]
    
    x = np.arange(len(joint_names))
    width = 0.35
    axes[0, 1].bar(x - width/2, joint_errors_rigid, width, label='Rigid', color=colors[0], alpha=0.8)
    axes[0, 1].bar(x + width/2, joint_errors_sim, width, label='Similarity', color=colors[2], alpha=0.8)
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(joint_names, rotation=45, ha='right', fontsize=9)
    axes[0, 1].set_ylabel('Mean Error (pixels)', fontsize=11)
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
    axes[1, 0].set_xlabel('Error (pixels)', fontsize=11)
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
    ║       TASK 3a - MoCap vs Annotations SUMMARY                 ║
    ╠══════════════════════════════════════════════════════════════╣
    ║                                                              ║
    ║  Metric              Rigid (no scale)    Similarity (scale)  ║
    ║  ────────────────────────────────────────────────────────    ║
    ║  Count               {metrics_rigid['count']:8.0f}            {metrics_sim['count']:8.0f}            ║
    ║  MPJPE (px)          {metrics_rigid['mpjpe']:8.3f}            {metrics_sim['mpjpe']:8.3f}            ║
    ║  MSE (px²)           {metrics_rigid['mse']:8.3f}            {metrics_sim['mse']:8.3f}            ║
    ║  RMSE (px)           {metrics_rigid['rmse']:8.3f}            {metrics_sim['rmse']:8.3f}            ║
    ║  Median (px)         {metrics_rigid['median']:8.3f}            {metrics_sim['median']:8.3f}            ║
    ║  25th Percentile     {metrics_rigid['p25']:8.3f}            {metrics_sim['p25']:8.3f}            ║
    ║  75th Percentile     {metrics_rigid['p75']:8.3f}            {metrics_sim['p75']:8.3f}            ║
    ║  Max (px)            {metrics_rigid['max']:8.3f}            {metrics_sim['max']:8.3f}            ║
    ║  Min (px)            {metrics_rigid['min']:8.3f}            {metrics_sim['min']:8.3f}            ║
    ╚══════════════════════════════════════════════════════════════╝
    """
    axes[1, 1].text(0.5, 0.5, summary_text, transform=axes[1, 1].transAxes, fontsize=10,
                    verticalalignment='center', horizontalalignment='center',
                    fontfamily='monospace', bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.3))
    
    plt.tight_layout()
    plot_path = os.path.join(output_dir, 'evaluation_3d_reprojection_plots.png')
    plt.savefig(plot_path, dpi=200, bbox_inches='tight', facecolor='white')
    print(f"  ✓ Saved: {plot_path}")
    plt.close()


def main():
    print("=" * 70)
    print("TASK 3a - MoCap vs Annotations Accuracy")
    print("MoCap 3D → Align → Reproject 2D → Compare with Annotations")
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
    
    # === 3. Load camera calibrations ===
    print("\n[3/6] Loading camera calibrations...")
    camera_data_path = os.path.join(base_dir, 'data', 'camera_data')
    calibrator = CameraCalibrator(camera_data_path)
    camera_params = calibrator.load_all_cameras()
    selected_cameras = [2, 8]
    print(f"  ✓ Using cameras: {selected_cameras}")
    
    # === 4. Load MoCap and triangulate RGB for 3D alignment ===
    print("\n[4/6] Loading MoCap and computing 3D alignment...")
    mocap_path = os.path.join(base_dir, 'data', 'mocap_data', 'mocap_data.mat')
    mat = scipy.io.loadmat(mocap_path, struct_as_record=False, squeeze_me=True)
    nick_data = mat['Nick_2']
    pos = nick_data.Skeletons.PositionData
    mocap_labels = np.asarray(nick_data.Skeletons.SegmentLabels).astype(str).tolist()
    print(f"  ✓ MoCap: {pos.shape[2]} frames, {len(mocap_labels)} joints")
    
    # Triangulate RGB to get reference 3D for alignment
    triangulator = Triangulator()
    frame_ids = sorted(loader.get_frame_ids())
    
    # Collect corresponding 3D points for global alignment
    all_rgb_3d = []
    all_mocap_3d = []
    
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
        
        # Get corresponding points
        for rgb_name, mocap_name in JOINT_MAPPING.items():
            if rgb_name in keypoint_names and mocap_name in mocap_labels:
                rgb_idx = keypoint_names.index(rgb_name)
                mocap_idx = mocap_labels.index(mocap_name)
                
                rgb_pt = rgb_3d[rgb_idx]
                mocap_pt = mocap_3d[mocap_idx]
                
                if not np.isnan(rgb_pt).any() and not np.isnan(mocap_pt).any():
                    all_rgb_3d.append(rgb_pt)
                    all_mocap_3d.append(mocap_pt)
    
    all_rgb_3d = np.array(all_rgb_3d)
    all_mocap_3d = np.array(all_mocap_3d)
    
    # Compute 3D Procrustes (MoCap → RGB coordinate system)
    s_3d, R_3d, t_3d = umeyama_alignment(all_mocap_3d, all_rgb_3d, with_scale=True)
    print(f"  ✓ 3D alignment scale: {s_3d:.4f}")
    
    # === 5. Collect MoCap reprojected vs Annotations ===
    print("\n[5/6] Computing MoCap reprojection errors...")
    
    all_mocap_2d = []
    all_ann_2d = []
    per_joint_mocap_2d = {name: [] for name in JOINT_MAPPING.keys()}
    per_joint_ann_2d = {name: [] for name in JOINT_MAPPING.keys()}
    
    for frame_id in frame_ids:
        mocap_frame = int(mocap_start_frame + frame_id * FRAME_RATIO)
        if mocap_frame >= pos.shape[2]:
            continue
        
        # Get MoCap 3D and align to RGB coordinate system
        mocap_3d = extract_mocap_pose(pos, mocap_labels, mocap_frame)
        mocap_3d_aligned = apply_transform(mocap_3d, s_3d, R_3d, t_3d)
        
        for cam_id in selected_cameras:
            ann = loader.get_annotation(frame_id, cam_id)
            if ann is None:
                continue
            
            # Reproject aligned MoCap to 2D
            mocap_2d = reproject_3d_to_2d(mocap_3d_aligned, cam_id, camera_params)
            ann_2d = ann['points_2d'][:, :2]
            
            # Collect corresponding points
            for rgb_name, mocap_name in JOINT_MAPPING.items():
                if rgb_name in keypoint_names and mocap_name in mocap_labels:
                    rgb_idx = keypoint_names.index(rgb_name)
                    mocap_idx = mocap_labels.index(mocap_name)
                    
                    mocap_pt = mocap_2d[mocap_idx]
                    ann_pt = ann_2d[rgb_idx]
                    
                    if not np.isnan(mocap_pt).any() and not np.isnan(ann_pt).any():
                        all_mocap_2d.append(mocap_pt)
                        all_ann_2d.append(ann_pt)
                        per_joint_mocap_2d[rgb_name].append(mocap_pt)
                        per_joint_ann_2d[rgb_name].append(ann_pt)
    
    all_mocap_2d = np.array(all_mocap_2d)
    all_ann_2d = np.array(all_ann_2d)
    
    print(f"  ✓ Collected {len(all_mocap_2d)} point pairs")
    
    # Compute 2D Procrustes alignment
    s_rigid, R_rigid, t_rigid = umeyama_alignment(all_mocap_2d, all_ann_2d, with_scale=False)
    s_sim, R_sim, t_sim = umeyama_alignment(all_mocap_2d, all_ann_2d, with_scale=True)
    
    print(f"  ✓ 2D Similarity scale: {s_sim:.6f}")
    
    # Apply alignments and compute errors
    aligned_rigid = apply_transform(all_mocap_2d, s_rigid, R_rigid, t_rigid)
    aligned_sim = apply_transform(all_mocap_2d, s_sim, R_sim, t_sim)
    
    errors_rigid = np.linalg.norm(aligned_rigid - all_ann_2d, axis=1)
    errors_sim = np.linalg.norm(aligned_sim - all_ann_2d, axis=1)
    
    # Compute normalization factor (bounding box diagonal of ground truth skeleton)
    # This normalizes errors to be scale-invariant
    bbox_min = np.min(all_ann_2d, axis=0)
    bbox_max = np.max(all_ann_2d, axis=0)
    bbox_diagonal = np.linalg.norm(bbox_max - bbox_min)
    
    errors_rigid_normalized = errors_rigid / bbox_diagonal
    errors_sim_normalized = errors_sim / bbox_diagonal
    
    print(f"  ✓ Bounding box diagonal: {bbox_diagonal:.2f} px")
    
    # Per-joint errors
    per_joint_errors = {}
    for name in JOINT_MAPPING.keys():
        if len(per_joint_mocap_2d[name]) > 0:
            pts_mocap = np.array(per_joint_mocap_2d[name])
            pts_ann = np.array(per_joint_ann_2d[name])
            
            aligned_r = apply_transform(pts_mocap, s_rigid, R_rigid, t_rigid)
            aligned_s = apply_transform(pts_mocap, s_sim, R_sim, t_sim)
            
            per_joint_errors[name] = {
                'rigid': np.mean(np.linalg.norm(aligned_r - pts_ann, axis=1)),
                'similarity': np.mean(np.linalg.norm(aligned_s - pts_ann, axis=1))
            }
    
    # Print results
    metrics_rigid = compute_metrics(errors_rigid)
    metrics_sim = compute_metrics(errors_sim)
    metrics_rigid_norm = compute_metrics(errors_rigid_normalized)
    metrics_sim_norm = compute_metrics(errors_sim_normalized)
    
    print("\n" + "=" * 70)
    print("RESULTS - MoCap vs Annotations (with 2D Procrustes)")
    print("=" * 70)
    
    print(f"\n{'Metric':<20} {'Rigid (no scale)':<20} {'Similarity (scale)':<20}")
    print("-" * 60)
    print(f"{'Count':<20} {metrics_rigid['count']:<20.3f} {metrics_sim['count']:<20.3f}")
    print(f"{'MPJPE (px)':<20} {metrics_rigid['mpjpe']:<20.3f} {metrics_sim['mpjpe']:<20.3f}")
    print(f"{'MSE (px²)':<20} {metrics_rigid['mse']:<20.3f} {metrics_sim['mse']:<20.3f}")
    print(f"{'RMSE (px)':<20} {metrics_rigid['rmse']:<20.3f} {metrics_sim['rmse']:<20.3f}")
    print(f"{'Median (px)':<20} {metrics_rigid['median']:<20.3f} {metrics_sim['median']:<20.3f}")
    print(f"{'25th Percentile':<20} {metrics_rigid['p25']:<20.3f} {metrics_sim['p25']:<20.3f}")
    print(f"{'75th Percentile':<20} {metrics_rigid['p75']:<20.3f} {metrics_sim['p75']:<20.3f}")
    print(f"{'Max (px)':<20} {metrics_rigid['max']:<20.3f} {metrics_sim['max']:<20.3f}")
    print(f"{'Min (px)':<20} {metrics_rigid['min']:<20.3f} {metrics_sim['min']:<20.3f}")
    
    print("\n" + "=" * 70)
    print("RESULTS - NORMALIZED (divided by bounding box diagonal)")
    print("=" * 70)
    
    print(f"\n{'Metric':<20} {'Rigid (no scale)':<20} {'Similarity (scale)':<20}")
    print("-" * 60)
    print(f"{'MPJPE (norm)':<20} {metrics_rigid_norm['mpjpe']:<20.3f} {metrics_sim_norm['mpjpe']:<20.3f}")
    print(f"{'RMSE (norm)':<20} {metrics_rigid_norm['rmse']:<20.3f} {metrics_sim_norm['rmse']:<20.3f}")
    print(f"{'Median (norm)':<20} {metrics_rigid_norm['median']:<20.3f} {metrics_sim_norm['median']:<20.3f}")
    print(f"{'25th Percentile':<20} {metrics_rigid_norm['p25']:<20.3f} {metrics_sim_norm['p25']:<20.3f}")
    print(f"{'75th Percentile':<20} {metrics_rigid_norm['p75']:<20.3f} {metrics_sim_norm['p75']:<20.3f}")
    print(f"{'Min (norm)':<20} {metrics_rigid_norm['min']:<20.3f} {metrics_sim_norm['min']:<20.3f}")
    print(f"{'Max (norm)':<20} {metrics_rigid_norm['max']:<20.3f} {metrics_sim_norm['max']:<20.3f}")
    
    # === 6. Save results ===
    print("\n[6/6] Saving results...")
    
    output_dir = os.path.join(base_dir, 'outputs', 'task3a')
    os.makedirs(output_dir, exist_ok=True)
    
    # CSV
    csv_path = os.path.join(output_dir, 'evaluation_3d_reprojection.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Metric', 'Rigid_no_scale', 'Similarity_with_scale'])
        writer.writerow(['Count', f"{metrics_rigid['count']:.3f}", f"{metrics_sim['count']:.3f}"])
        writer.writerow(['MPJPE (px)', f"{metrics_rigid['mpjpe']:.3f}", f"{metrics_sim['mpjpe']:.3f}"])
        writer.writerow(['MSE (px^2)', f"{metrics_rigid['mse']:.3f}", f"{metrics_sim['mse']:.3f}"])
        writer.writerow(['RMSE (px)', f"{metrics_rigid['rmse']:.3f}", f"{metrics_sim['rmse']:.3f}"])
        writer.writerow(['Median (px)', f"{metrics_rigid['median']:.3f}", f"{metrics_sim['median']:.3f}"])
        writer.writerow(['25th Percentile (px)', f"{metrics_rigid['p25']:.3f}", f"{metrics_sim['p25']:.3f}"])
        writer.writerow(['75th Percentile (px)', f"{metrics_rigid['p75']:.3f}", f"{metrics_sim['p75']:.3f}"])
        writer.writerow(['Max (px)', f"{metrics_rigid['max']:.3f}", f"{metrics_sim['max']:.3f}"])
        writer.writerow(['Min (px)', f"{metrics_rigid['min']:.3f}", f"{metrics_sim['min']:.3f}"])
        writer.writerow([])
        writer.writerow(['--- NORMALIZED (bbox diagonal) ---', '', ''])
        writer.writerow(['MPJPE (norm)', f"{metrics_rigid_norm['mpjpe']:.3f}", f"{metrics_sim_norm['mpjpe']:.3f}"])
        writer.writerow(['RMSE (norm)', f"{metrics_rigid_norm['rmse']:.3f}", f"{metrics_sim_norm['rmse']:.3f}"])
        writer.writerow(['Median (norm)', f"{metrics_rigid_norm['median']:.3f}", f"{metrics_sim_norm['median']:.3f}"])
        writer.writerow(['25th Percentile (norm)', f"{metrics_rigid_norm['p25']:.3f}", f"{metrics_sim_norm['p25']:.3f}"])
        writer.writerow(['75th Percentile (norm)', f"{metrics_rigid_norm['p75']:.3f}", f"{metrics_sim_norm['p75']:.3f}"])
        writer.writerow(['Min (norm)', f"{metrics_rigid_norm['min']:.3f}", f"{metrics_sim_norm['min']:.3f}"])
        writer.writerow(['Max (norm)', f"{metrics_rigid_norm['max']:.3f}", f"{metrics_sim_norm['max']:.3f}"])
    print(f"  ✓ Saved: {csv_path}")
    
    # JSON
    json_results = {
        'task3a_mocap_vs_annotations': {
            'rigid_no_scale': metrics_rigid,
            'similarity_with_scale': metrics_sim,
        },
        'per_joint_errors': per_joint_errors,
        'alignment': {
            '3d_scale': float(s_3d),
            '2d_similarity_scale': float(s_sim)
        },
        'metadata': {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'mocap_start_frame': mocap_start_frame,
            'cameras_used': selected_cameras,
            'total_points': len(all_mocap_2d)
        }
    }
    
    json_path = os.path.join(output_dir, 'evaluation_3d_reprojection.json')
    with open(json_path, 'w') as f:
        json.dump(json_results, f, indent=2)
    print(f"  ✓ Saved: {json_path}")
    
    # Plots
    create_plots(errors_rigid, errors_sim, per_joint_errors, output_dir)
    
    print("\n" + "=" * 70)
    print("EVALUATION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
