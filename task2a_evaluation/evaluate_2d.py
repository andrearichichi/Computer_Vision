import numpy as np
import cv2
import json
import csv
import sys
import os
import matplotlib.pyplot as plt
from pathlib import Path

# Aggiungi il path della cartella utils
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'utils'))

import coco_data_loader
import camera_calibration
import pose_triangulation

"""
Task 2a - 2D Evaluation
Reprojects 3D poses back to 2D camera views and compares with original annotations.
Computes MPJPE (Mean Per Joint Position Error) and MSE for evaluation.
"""

def reproject_points_to_2d(points_3d, cam_id, camera_calibrations_dict):
    """
    Reproject 3D points to 2D using camera calibration parameters.
    
    Args:
        points_3d (np.ndarray): 3D points (N x 3)
        cam_id (int): Camera ID
        camera_calibrations_dict (dict): Dictionary with calibration parameters
        
    Returns:
        np.ndarray: Reprojected 2D points (N x 2)
    """
    if cam_id not in camera_calibrations_dict:
        print(f"No calibration data found for camera {cam_id} during reprojection.")
        return np.full((points_3d.shape[0], 2), np.nan)

    calib_params = camera_calibrations_dict[cam_id]
    rvec = calib_params['rotation_vector']
    tvec = calib_params['translation_vector']
    K_matrix = calib_params['camera_matrix']
    # Use zero distortion for rectified images (distortion already removed)
    dist_coeffs = np.zeros(5)

    # Handle NaN points: reproject only valid 3D points
    valid_mask_3d = ~np.isnan(points_3d).any(axis=1)
    reprojected_2d_full = np.full((points_3d.shape[0], 2), np.nan)

    if np.any(valid_mask_3d):
        points_3d_valid = points_3d[valid_mask_3d]
        reprojected_subset, _ = cv2.projectPoints(points_3d_valid, rvec, tvec, K_matrix, dist_coeffs)
        reprojected_2d_full[valid_mask_3d] = reprojected_subset.squeeze(axis=1)
        
    return reprojected_2d_full


def compute_mpjpe_2d(points_2d_gt, points_2d_pred):
    """
    Compute Mean Per Joint Position Error (MPJPE) in 2D.
    
    Args:
        points_2d_gt (np.ndarray): Ground truth 2D points (N x 2)
        points_2d_pred (np.ndarray): Predicted 2D points (N x 2)
        
    Returns:
        float: MPJPE in pixels
    """
    # Only compute error for valid points (non-NaN in both)
    valid_mask = ~(np.isnan(points_2d_gt).any(axis=1) | np.isnan(points_2d_pred).any(axis=1))
    
    if not np.any(valid_mask):
        return np.nan
    
    # Compute Euclidean distance for each joint
    per_joint_errors = np.linalg.norm(points_2d_gt[valid_mask] - points_2d_pred[valid_mask], axis=1)
    mpjpe = np.mean(per_joint_errors)
    
    return mpjpe


def compute_mse_2d(points_2d_gt, points_2d_pred):
    """
    Compute Mean Squared Error (MSE) in 2D.
    
    Args:
        points_2d_gt (np.ndarray): Ground truth 2D points (N x 2)
        points_2d_pred (np.ndarray): Predicted 2D points (N x 2)
        
    Returns:
        float: MSE in pixels^2
    """
    valid_mask = ~(np.isnan(points_2d_gt).any(axis=1) | np.isnan(points_2d_pred).any(axis=1))
    
    if not np.any(valid_mask):
        return np.nan
    
    squared_errors = np.sum((points_2d_gt[valid_mask] - points_2d_pred[valid_mask])**2, axis=1)
    mse = np.mean(squared_errors)
    
    return mse


def evaluate_2d_reprojection():
    """
    Main evaluation function for Task 2a.
    """
    print("="*70)
    print("TASK 2a - 2D REPROJECTION EVALUATION")
    print("="*70)
    
    # Load annotations (rectified)
    print("\nLoading rectified annotations...")
    json_path = "../data/annotations/_annotations_rectified.coco.json"
    loader = coco_data_loader.COCODataLoader(json_path)
    annotations, keypoint_names, skeleton_bones = loader.load()
    
    # Load camera calibrations
    print("Loading camera calibrations...")
    calib_dir = "../data/camera_data"
    calibrator = camera_calibration.CameraCalibrator(calib_dir)
    camera_params = calibrator.load_all_cameras()
    
    # Initialize triangulator
    triangulator = pose_triangulation.Triangulator()
    
    # Use only cameras 2 and 8 (best combination based on testing)
    selected_cameras = [2, 8]
    print(f"Using only cameras: {selected_cameras}")
    
    # Get frame IDs
    frame_ids = loader.get_frame_ids()
    print(f"Evaluating {len(frame_ids)} frames...\n")
    
    # Storage for results
    all_errors_mpjpe = []
    all_errors_mse = []
    per_camera_mpjpe = {cam_id: [] for cam_id in camera_params.keys()}
    per_camera_mse = {cam_id: [] for cam_id in camera_params.keys()}
    
    # Process each frame
    for frame_id in frame_ids:
        cam_ids = loader.get_camera_ids(frame_id)
        
        # Filter to only use selected cameras
        cam_ids = [cid for cid in cam_ids if cid in selected_cameras]
        
        # Collect keypoints and projection matrices
        keypoints_views = {}
        projection_matrices_views = {}
        
        for cam_id in cam_ids:
            ann = loader.get_annotation(frame_id, cam_id)
            P = calibrator.get_projection_matrix(cam_id)
            if ann is None or P is None:
                continue
            keypoints_views[cam_id] = ann['points_2d']
            projection_matrices_views[cam_id] = P
        
        if len(keypoints_views) < 2:
            continue
        
        # Triangulate 3D pose
        pose_3d = triangulator.triangulate_pose(keypoints_views, projection_matrices_views)
        
        # Reproject and evaluate for each camera
        for cam_id in keypoints_views.keys():
            # Ground truth 2D points (rectified annotations)
            points_2d_gt = keypoints_views[cam_id][:, :2]  # Remove visibility
            
            # Reproject 3D to 2D
            points_2d_reproj = reproject_points_to_2d(pose_3d, cam_id, camera_params)
            
            # Compute errors
            mpjpe = compute_mpjpe_2d(points_2d_gt, points_2d_reproj)
            mse = compute_mse_2d(points_2d_gt, points_2d_reproj)
            
            if not np.isnan(mpjpe):
                all_errors_mpjpe.append(mpjpe)
                per_camera_mpjpe[cam_id].append(mpjpe)
            
            if not np.isnan(mse):
                all_errors_mse.append(mse)
                per_camera_mse[cam_id].append(mse)
    
    # Compute statistics
    print("="*70)
    print("RESULTS - 2D REPROJECTION ERROR")
    print("="*70)
    
    if all_errors_mpjpe:
        print(f"\nOverall MPJPE: {np.mean(all_errors_mpjpe):.2f} ± {np.std(all_errors_mpjpe):.2f} pixels")
        print(f"Overall MSE:   {np.mean(all_errors_mse):.2f} ± {np.std(all_errors_mse):.2f} pixels²")
        print(f"Min MPJPE:     {np.min(all_errors_mpjpe):.2f} pixels")
        print(f"Max MPJPE:     {np.max(all_errors_mpjpe):.2f} pixels")
        
        print("\n" + "-"*70)
        print("PER-CAMERA BREAKDOWN:")
        print("-"*70)
        for cam_id in sorted(per_camera_mpjpe.keys()):
            if per_camera_mpjpe[cam_id]:
                mpjpe_cam = np.mean(per_camera_mpjpe[cam_id])
                mse_cam = np.mean(per_camera_mse[cam_id])
                print(f"Camera {cam_id:2d}: MPJPE = {mpjpe_cam:6.2f} px, MSE = {mse_cam:8.2f} px²")
    else:
        print("\n❌ No valid reprojections to evaluate!")
        return
    
    # Save results to JSON
    results = {
        'overall': {
            'mpjpe_mean': float(np.mean(all_errors_mpjpe)),
            'mpjpe_std': float(np.std(all_errors_mpjpe)),
            'mpjpe_min': float(np.min(all_errors_mpjpe)),
            'mpjpe_max': float(np.max(all_errors_mpjpe)),
            'mse_mean': float(np.mean(all_errors_mse)),
            'mse_std': float(np.std(all_errors_mse)),
        },
        'per_camera': {}
    }
    
    for cam_id in sorted(per_camera_mpjpe.keys()):
        if per_camera_mpjpe[cam_id]:
            results['per_camera'][f'camera_{cam_id}'] = {
                'mpjpe_mean': float(np.mean(per_camera_mpjpe[cam_id])),
                'mse_mean': float(np.mean(per_camera_mse[cam_id])),
                'num_samples': len(per_camera_mpjpe[cam_id])
            }
    
    output_path = "../outputs/task2a/evaluation_2d_results.json"
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n✓ Results saved to: {output_path}")
    
    # Save results to CSV
    csv_output_path = "../outputs/task2a/evaluation_2d_results.csv"
    with open(csv_output_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        # Write header
        writer.writerow(['Metric', 'Value', 'Unit'])
        # Overall metrics
        writer.writerow(['MPJPE Mean', f"{results['overall']['mpjpe_mean']:.4f}", 'pixels'])
        writer.writerow(['MPJPE Std', f"{results['overall']['mpjpe_std']:.4f}", 'pixels'])
        writer.writerow(['MPJPE Min', f"{results['overall']['mpjpe_min']:.4f}", 'pixels'])
        writer.writerow(['MPJPE Max', f"{results['overall']['mpjpe_max']:.4f}", 'pixels'])
        writer.writerow(['MSE Mean', f"{results['overall']['mse_mean']:.4f}", 'pixels²'])
        writer.writerow(['MSE Std', f"{results['overall']['mse_std']:.4f}", 'pixels²'])
        writer.writerow([])
        # Per-camera metrics
        writer.writerow(['Camera', 'MPJPE Mean', 'MSE Mean', 'Num Samples'])
        for cam_name, cam_data in results['per_camera'].items():
            writer.writerow([cam_name, f"{cam_data['mpjpe_mean']:.4f}", f"{cam_data['mse_mean']:.4f}", cam_data['num_samples']])
    print(f"✓ CSV results saved to: {csv_output_path}")
    
    # Create visualization
    create_error_plots(all_errors_mpjpe, per_camera_mpjpe, all_errors_mse)
    
    print("\n" + "="*70)
    print("EVALUATION COMPLETE!")
    print("="*70)


def create_error_plots(all_mpjpe, per_camera_mpjpe, all_mse):
    """
    Create visualization plots for reprojection errors.
    """
    # Set style
    plt.style.use('seaborn-v0_8-whitegrid')
    colors = ['#3498db', '#e74c3c', '#2ecc71', '#9b59b6', '#f39c12']
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Task 2a - 2D Reprojection Evaluation Results', fontsize=16, fontweight='bold', y=1.02)
    
    # Plot 1: MPJPE histogram
    axes[0, 0].hist(all_mpjpe, bins=25, edgecolor='white', alpha=0.8, color=colors[0])
    axes[0, 0].set_xlabel('MPJPE (pixels)', fontsize=11)
    axes[0, 0].set_ylabel('Frequency', fontsize=11)
    axes[0, 0].set_title('Distribution of MPJPE', fontsize=12, fontweight='bold')
    axes[0, 0].axvline(np.mean(all_mpjpe), color=colors[1], linestyle='--', linewidth=2, label=f'Mean: {np.mean(all_mpjpe):.2f} px')
    axes[0, 0].axvline(np.median(all_mpjpe), color=colors[2], linestyle=':', linewidth=2, label=f'Median: {np.median(all_mpjpe):.2f} px')
    axes[0, 0].legend(fontsize=10)
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Per-camera MPJPE bar chart
    cam_ids = sorted([cid for cid in per_camera_mpjpe.keys() if per_camera_mpjpe[cid]])
    cam_means = [np.mean(per_camera_mpjpe[cid]) for cid in cam_ids]
    cam_stds = [np.std(per_camera_mpjpe[cid]) for cid in cam_ids]
    x_pos = np.arange(len(cam_ids))
    bars = axes[0, 1].bar(x_pos, cam_means, yerr=cam_stds, capsize=5, edgecolor='white', alpha=0.8, color=[colors[i % len(colors)] for i in range(len(cam_ids))])
    axes[0, 1].set_xticks(x_pos)
    axes[0, 1].set_xticklabels([f'Camera {cid}' for cid in cam_ids], fontsize=10)
    axes[0, 1].set_ylabel('Mean MPJPE (pixels)', fontsize=11)
    axes[0, 1].set_title('MPJPE per Camera (with std)', fontsize=12, fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3, axis='y')
    # Add value labels on bars
    for bar, val in zip(bars, cam_means):
        axes[0, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, f'{val:.2f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # Plot 3: MSE histogram
    axes[1, 0].hist(all_mse, bins=25, edgecolor='white', alpha=0.8, color=colors[4])
    axes[1, 0].set_xlabel('MSE (pixels²)', fontsize=11)
    axes[1, 0].set_ylabel('Frequency', fontsize=11)
    axes[1, 0].set_title('Distribution of MSE', fontsize=12, fontweight='bold')
    axes[1, 0].axvline(np.mean(all_mse), color=colors[1], linestyle='--', linewidth=2, label=f'Mean: {np.mean(all_mse):.2f} px²')
    axes[1, 0].legend(fontsize=10)
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Summary statistics box
    axes[1, 1].axis('off')
    summary_text = f"""
    ╔══════════════════════════════════════════╗
    ║       2D EVALUATION SUMMARY              ║
    ╠══════════════════════════════════════════╣
    ║                                          ║
    ║  MPJPE (Mean Per Joint Position Error)   ║
    ║  ─────────────────────────────────────   ║
    ║  Mean:   {np.mean(all_mpjpe):8.2f} pixels              ║
    ║  Std:    {np.std(all_mpjpe):8.2f} pixels              ║
    ║  Min:    {np.min(all_mpjpe):8.2f} pixels              ║
    ║  Max:    {np.max(all_mpjpe):8.2f} pixels              ║
    ║                                          ║
    ║  MSE (Mean Squared Error)                ║
    ║  ─────────────────────────────────────   ║
    ║  Mean:   {np.mean(all_mse):8.2f} pixels²             ║
    ║  Std:    {np.std(all_mse):8.2f} pixels²             ║
    ║                                          ║
    ║  Samples: {len(all_mpjpe):5d}                         ║
    ╚══════════════════════════════════════════╝
    """
    axes[1, 1].text(0.5, 0.5, summary_text, transform=axes[1, 1].transAxes, fontsize=11, 
                    verticalalignment='center', horizontalalignment='center',
                    fontfamily='monospace', bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.3))
    
    plt.tight_layout()
    plt.savefig('../outputs/task2a/evaluation_2d_plots.png', dpi=200, bbox_inches='tight', facecolor='white')
    print(f"✓ Plots saved to: ../outputs/task2a/evaluation_2d_plots.png")
    plt.close()


if __name__ == "__main__":
    evaluate_2d_reprojection()
