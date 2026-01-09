import json
import numpy as np
import cv2
import os
from pathlib import Path

"""
Rectify 2D annotations by applying undistortion to keypoint coordinates.
Takes annotations made on distorted videos and corrects them using camera calibration.
"""

def load_calibration(calib_path):
    """
    Load camera calibration parameters from JSON file.
    
    Args:
        calib_path (str): Path to calibration JSON file
        
    Returns:
        tuple: (mtx, dist) - Camera matrix and distortion coefficients
    """
    with open(calib_path, 'r') as f:
        calib = json.load(f)
    mtx = np.array(calib["mtx"], dtype=np.float32)
    dist = np.array(calib["dist"], dtype=np.float32)
    return mtx, dist


def undistort_point(point_2d, mtx, dist):
    """
    Undistort a single 2D point using camera calibration.
    
    Args:
        point_2d (array): [x, y, visibility] coordinates
        mtx (array): Camera matrix
        dist (array): Distortion coefficients
        
    Returns:
        array: Undistorted [x, y, visibility] coordinates
    """
    # Check if point is valid (not NaN)
    if np.isnan(point_2d[0]) or np.isnan(point_2d[1]):
        return point_2d
    
    # Reshape point for cv2.undistortPoints
    pt = np.array([[point_2d[0], point_2d[1]]], dtype=np.float32)
    
    # Apply undistortion
    pt_undistorted = cv2.undistortPoints(pt, mtx, dist, P=mtx)
    
    # Return undistorted coordinates with original visibility
    return np.array([pt_undistorted[0, 0, 0], pt_undistorted[0, 0, 1], point_2d[2]])


def rectify_annotations(annotations_path, calib_dir, output_path):
    """
    Rectify all annotations in a COCO JSON file.
    
    Args:
        annotations_path (str): Path to input COCO annotations JSON
        calib_dir (str): Directory containing camera calibrations
        output_path (str): Path where to save rectified annotations
    """
    print(f"Loading annotations from: {annotations_path}")
    with open(annotations_path, 'r') as f:
        coco_data = json.load(f)
    
    # Load calibrations for all cameras
    calibrations = {}
    for cam_folder in os.listdir(calib_dir):
        cam_path = os.path.join(calib_dir, cam_folder)
        if not os.path.isdir(cam_path) or not cam_folder.startswith('cam_'):
            continue
        
        cam_id = int(cam_folder.split('_')[1])
        calib_path = os.path.join(cam_path, 'calib', 'camera_calib.json')
        
        if os.path.exists(calib_path):
            mtx, dist = load_calibration(calib_path)
            calibrations[cam_id] = (mtx, dist)
            print(f"  Loaded calibration for camera {cam_id}")
    
    if not calibrations:
        print("❌ No calibrations found!")
        return
    
    print(f"\nRectifying annotations for {len(coco_data['annotations'])} annotations...")
    
    # Create mapping from image_id to camera_id
    image_to_camera = {}
    for img in coco_data['images']:
        # Extract camera ID from filename (e.g., 'out13_frame_0016.png' -> 13)
        filename = img['file_name']
        import re
        match = re.search(r'out(\d+)_', filename)
        if match:
            image_to_camera[img['id']] = int(match.group(1))
    
    # Process each annotation
    rectified_count = 0
    for ann in coco_data['annotations']:
        image_id = ann['image_id']
        
        if image_id not in image_to_camera:
            print(f"  ⚠️  Cannot determine camera for image_id {image_id}, skipping...")
            continue
        
        cam_id = image_to_camera[image_id]
        
        if cam_id not in calibrations:
            print(f"  ⚠️  Camera {cam_id} calibration not found, skipping...")
            continue
        
        mtx, dist = calibrations[cam_id]
        
        # Get keypoints (COCO format: [x1, y1, v1, x2, y2, v2, ...])
        keypoints = np.array(ann['keypoints']).reshape(-1, 3)
        
        # Undistort each keypoint
        keypoints_rectified = []
        for kp in keypoints:
            kp_undistorted = undistort_point(kp, mtx, dist)
            keypoints_rectified.extend(kp_undistorted.tolist())
        
        # Update annotation with rectified keypoints
        ann['keypoints'] = keypoints_rectified
        rectified_count += 1
    
    print(f"✓ Rectified {rectified_count} annotations")
    
    # Save rectified annotations
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    with open(output_path, 'w') as f:
        json.dump(coco_data, f, indent=2)
    
    print(f"✓ Saved rectified annotations to: {output_path}")


def main():
    """
    Main function to rectify annotations.
    """
    # Paths
    annotations_path = "data/annotations/_annotations.coco.json"
    calib_dir = "data/camera_data"
    output_path = "data/annotations/_annotations_rectified.coco.json"
    
    # Check if input file exists
    if not os.path.exists(annotations_path):
        print(f"❌ Annotations file not found: {annotations_path}")
        return
    
    if not os.path.exists(calib_dir):
        print(f"❌ Calibration directory not found: {calib_dir}")
        return
    
    print("="*60)
    print("RECTIFYING 2D ANNOTATIONS")
    print("="*60)
    
    rectify_annotations(annotations_path, calib_dir, output_path)
    
    print("\n" + "="*60)
    print("DONE!")
    print("="*60)
    print(f"\nOriginal annotations: {annotations_path}")
    print(f"Rectified annotations: {output_path}")
    print("\nYou can now use the rectified annotations for triangulation.")


if __name__ == "__main__":
    main()
