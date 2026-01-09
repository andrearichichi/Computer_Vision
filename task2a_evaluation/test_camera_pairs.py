import numpy as np
import itertools
import sys
import os

# Aggiungi il path della cartella utils
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'utils'))

import coco_data_loader
import camera_calibration
import pose_triangulation

"""
Test all possible camera pair combinations to find the best one.
Evaluates based on:
1. Reprojection error
2. 3D pose quality (distance consistency)
"""

def compute_reprojection_error(pose_3d, keypoints_2d, P):
    """Compute average reprojection error"""
    errors = []
    for i, pt_3d in enumerate(pose_3d):
        if np.isnan(pt_3d).any() or np.isnan(keypoints_2d[i]).any():
            continue
        
        pt_3d_h = np.append(pt_3d, 1.0)
        pt_2d_proj = P @ pt_3d_h
        pt_2d_proj = pt_2d_proj[:2] / pt_2d_proj[2]
        
        pt_2d_obs = keypoints_2d[i, :2]
        error = np.linalg.norm(pt_2d_proj - pt_2d_obs)
        errors.append(error)
    
    return np.mean(errors) if errors else np.nan


def compute_bone_lengths(pose_3d, skeleton_bones):
    """Compute average bone length for quality assessment"""
    lengths = []
    for (i, j) in skeleton_bones:
        if i < len(pose_3d) and j < len(pose_3d):
            if not (np.isnan(pose_3d[i]).any() or np.isnan(pose_3d[j]).any()):
                length = np.linalg.norm(pose_3d[i] - pose_3d[j])
                lengths.append(length)
    return np.mean(lengths) if lengths else np.nan


def test_camera_pair(cam1, cam2, loader, calibrator, triangulator, skeleton_bones):
    """Test a specific camera pair combination"""
    frame_ids = loader.get_frame_ids()
    
    all_reproj_errors = []
    all_bone_lengths = []
    valid_frames = 0
    
    for frame_id in frame_ids:
        # Get annotations for both cameras
        ann1 = loader.get_annotation(frame_id, cam1)
        ann2 = loader.get_annotation(frame_id, cam2)
        P1 = calibrator.get_projection_matrix(cam1)
        P2 = calibrator.get_projection_matrix(cam2)
        
        if ann1 is None or ann2 is None or P1 is None or P2 is None:
            continue
        
        keypoints_views = {
            cam1: ann1['points_2d'],
            cam2: ann2['points_2d']
        }
        projection_matrices_views = {
            cam1: P1,
            cam2: P2
        }
        
        # Triangulate
        pose_3d = triangulator.triangulate_pose(keypoints_views, projection_matrices_views)
        
        # Compute reprojection errors
        error1 = compute_reprojection_error(pose_3d, ann1['points_2d'], P1)
        error2 = compute_reprojection_error(pose_3d, ann2['points_2d'], P2)
        
        if not np.isnan(error1) and not np.isnan(error2):
            all_reproj_errors.append((error1 + error2) / 2)
        
        # Compute bone lengths
        bone_length = compute_bone_lengths(pose_3d, skeleton_bones)
        if not np.isnan(bone_length):
            all_bone_lengths.append(bone_length)
        
        valid_frames += 1
    
    if not all_reproj_errors:
        return None
    
    return {
        'cameras': (cam1, cam2),
        'mean_reproj_error': np.mean(all_reproj_errors),
        'std_reproj_error': np.std(all_reproj_errors),
        'mean_bone_length': np.mean(all_bone_lengths) if all_bone_lengths else np.nan,
        'std_bone_length': np.std(all_bone_lengths) if all_bone_lengths else np.nan,
        'valid_frames': valid_frames
    }


def main():
    print("="*70)
    print("TESTING ALL CAMERA PAIR COMBINATIONS")
    print("="*70)
    
    # Load data
    print("\nLoading annotations...")
    json_path = "../data/annotations/_annotations_rectified.coco.json"
    loader = coco_data_loader.COCODataLoader(json_path)
    annotations, keypoint_names, skeleton_bones = loader.load()
    
    print("Loading calibrations...")
    calib_dir = "../data/camera_data"
    calibrator = camera_calibration.CameraCalibrator(calib_dir)
    camera_params = calibrator.load_all_cameras()
    
    triangulator = pose_triangulation.Triangulator()
    
    # Get all available cameras
    available_cameras = sorted(camera_params.keys())
    print(f"Available cameras: {available_cameras}\n")
    
    # Test all pairs
    results = []
    pairs = list(itertools.combinations(available_cameras, 2))
    
    print(f"Testing {len(pairs)} camera pairs...\n")
    
    for cam1, cam2 in pairs:
        print(f"Testing cameras {cam1} & {cam2}...", end=" ")
        result = test_camera_pair(cam1, cam2, loader, calibrator, triangulator, skeleton_bones)
        
        if result:
            results.append(result)
            print(f"✓ Error: {result['mean_reproj_error']:.2f}px")
        else:
            print("✗ Failed")
    
    # Sort by reprojection error
    results.sort(key=lambda x: x['mean_reproj_error'])
    
    # Display results
    print("\n" + "="*70)
    print("RESULTS - RANKED BY REPROJECTION ERROR")
    print("="*70)
    print(f"{'Rank':<6} {'Cameras':<12} {'Reproj Error':<20} {'Bone Length':<20} {'Frames'}")
    print("-"*70)
    
    for i, r in enumerate(results, 1):
        cam_str = f"{r['cameras'][0]} & {r['cameras'][1]}"
        error_str = f"{r['mean_reproj_error']:.2f} ± {r['std_reproj_error']:.2f}"
        bone_str = f"{r['mean_bone_length']:.0f} ± {r['std_bone_length']:.0f}" if not np.isnan(r['mean_bone_length']) else "N/A"
        
        marker = "⭐" if i <= 3 else "  "
        print(f"{marker} {i:<4} {cam_str:<12} {error_str:<20} {bone_str:<20} {r['valid_frames']}")
    
    print("\n" + "="*70)
    print("RECOMMENDATION")
    print("="*70)
    
    best = results[0]
    print(f"\n✅ Best camera pair: {best['cameras'][0]} & {best['cameras'][1]}")
    print(f"   Mean reprojection error: {best['mean_reproj_error']:.2f} px")
    print(f"   Mean bone length: {best['mean_bone_length']:.0f} mm")
    print(f"   Valid frames: {best['valid_frames']}/48")
    
    # Also show top 3
    print(f"\n📊 Top 3 combinations:")
    for i in range(min(3, len(results))):
        r = results[i]
        print(f"   {i+1}. Cameras {r['cameras'][0]} & {r['cameras'][1]}: {r['mean_reproj_error']:.2f}px error")


if __name__ == "__main__":
    main()
