import cv2
import numpy as np
import json
import os
import glob
import re

"""
Video rectification utility to remove lens distortion from camera videos.
Uses calibration parameters to undistort video frames.
"""

def load_calibration(calib_path):
    """
    Load the camera calibration parameters from a JSON file.
    
    Args:
        calib_path (str): Path to the calibration JSON file
        
    Returns:
        tuple: (mtx, dist) - Camera matrix and distortion coefficients
    """
    with open(calib_path, 'r') as f:
        calib = json.load(f)
    mtx = np.array(calib["mtx"], dtype=np.float32)
    dist = np.array(calib["dist"], dtype=np.float32)
    return mtx, dist


def process_video(video_path, calib_path, output_path):
    """
    Process a video to remove lens distortion using calibration parameters.
    
    Args:
        video_path (str): Path to the input video
        calib_path (str): Path to the calibration JSON file
        output_path (str): Path where to save the rectified video
    """
    mtx, dist = load_calibration(calib_path)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error opening video file: {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Pre-compute undistortion maps for efficiency
    grid_x, grid_y = np.meshgrid(np.arange(width), np.arange(height))
    pts = np.stack([grid_x, grid_y], axis=-1).astype(np.float32)
    pts = pts.reshape(-1, 1, 2)
    
    undistorted_pts = cv2.undistortPoints(pts, mtx, dist, P=mtx)
    undistorted_map = undistorted_pts.reshape(height, width, 2)
    map_x = undistorted_map[:, :, 0]
    map_y = undistorted_map[:, :, 1]
    
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Apply the undistortion map to the frame
        rectified_frame = cv2.remap(frame, map_x, map_y, interpolation=cv2.INTER_LINEAR)
        out.write(rectified_frame)
        frame_count += 1
        
        if frame_count % 50 == 0:
            print(f"  Processed {frame_count} frames...")
    
    cap.release()
    out.release()
    print(f"✓ Finished processing: {os.path.basename(video_path)} ({frame_count} frames)")


def main():
    """
    Main function to rectify all videos matching the pattern 'out*.mp4'.
    Assumes videos are named like 'out2.mp4', 'out5.mp4', etc.
    """
    # Find all video files matching the pattern (in data/videos/original)
    video_files = glob.glob("../data/videos/original/out*.mp4")
    
    if not video_files:
        print("No video files found matching pattern 'out*.mp4'")
        return
    
    print(f"Found {len(video_files)} video(s) to process\n")
    
    # Output directory for rectified videos
    output_dir = "../data/videos/rectified"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: {output_dir}\n")
    
    for video_path in video_files:
        basename = os.path.basename(video_path)
        
        # Extract camera index from filename (e.g., 'out2.mp4' -> '2')
        match = re.search(r'out(\d+)\.mp4', basename)
        if match:
            cam_index = match.group(1)
            calib_path = os.path.join("..", "data", "camera_data", f"cam_{cam_index}", "calib", "camera_calib.json")
        else:
            print(f"⚠ Could not extract camera index from filename: {video_path}")
            continue
        
        # Check if calibration file exists
        if not os.path.exists(calib_path):
            print(f"⚠ Calibration file not found: {calib_path}")
            continue
        
        # Output path for rectified video
        output_path = os.path.join(output_dir, basename)
        
        print(f"Processing: {basename}")
        print(f"  Using calibration: {calib_path}")
        process_video(video_path, calib_path, output_path)
        print()
    
    print("=" * 60)
    print(f"All videos processed! Rectified videos saved to: {output_dir}")


if __name__ == "__main__":
    main()
