import json
import os
import numpy as np
import cv2

"""
Camera calibration utilities for multi-camera pose estimation.
This module provides tools to load camera calibration parameters
and build projection matrices for 3D reconstruction tasks.
"""


class CameraCalibrator:
    """
    Handles loading and management of camera calibration parameters
    for multiple cameras in a multi-view setup.
    """
    
    def __init__(self, calib_dir):
        """
        Initialize the camera calibrator.
        
        Args:
            calib_dir (str): Path to the directory containing camera calibration data
        """
        self.calib_dir = calib_dir
        self.camera_params = {}
        self.projection_matrices = {}
        
    def load_all_cameras(self):
        """
        Load calibration parameters for all cameras in the calibration directory.
        
        Returns:
            dict: Dictionary mapping camera_id to calibration parameters
        """
        print(f"🔎 Searching calibration files in: {self.calib_dir}")
        
        if not os.path.exists(self.calib_dir):
            print(f"❗ Error: Directory not found {self.calib_dir}")
            return {}
        
        # Iterate through camera folders (e.g., cam_2, cam_5, cam_8, cam_13)
        for cam_folder in os.listdir(self.calib_dir):
            cam_path = os.path.join(self.calib_dir, cam_folder)
            
            # Check if it's a directory and follows the 'cam_X' naming convention
            if not os.path.isdir(cam_path):
                continue
            if not cam_folder.startswith('cam_'):
                continue
            
            # Extract camera ID from folder name
            try:
                cam_id_str = cam_folder.replace('cam_', '')
                cam_id = int(cam_id_str)
            except ValueError:
                print(f"  ⚠️ Invalid camera folder name: {cam_folder}. Skipped.")
                continue
            
            # Load calibration for this camera
            success = self._load_single_camera(cam_id, cam_path)
            if success:
                # Build projection matrix automatically
                self._build_projection_matrix_for_camera(cam_id)
        
        print(f"☑️ Loaded calibration for {len(self.camera_params)} cameras")
        return self.camera_params
    
    def _load_single_camera(self, cam_id, cam_path):
        """
        Load calibration parameters for a single camera.
        
        Args:
            cam_id (int): Camera ID
            cam_path (str): Path to the camera folder
            
        Returns:
            bool: True if successful, False otherwise
        """
        # Priority order for calibration files
        calib_files = [
            ('camera_calib_real.json', '_real'),
            ('camera_calib.json', 'standard')
        ]
        
        calib_file_path = None
        calib_type = None
        
        for filename, file_type in calib_files:
            file_path = os.path.join(cam_path, 'calib', filename)
            if os.path.exists(file_path):
                calib_file_path = file_path
                calib_type = file_type
                break
        
        if calib_file_path is None:
            print(f"  ❌ No calibration file found for camera {cam_id}. Skipped.")
            return False
        
        try:
            # Load JSON calibration data
            with open(calib_file_path, 'r') as f:
                params = json.load(f)
            
            # Extract calibration parameters
            camera_matrix = np.array(params['mtx'], dtype=np.float64)
            dist_coeffs = np.array(params['dist'], dtype=np.float64)
            rotation_vector = np.array(params['rvecs'], dtype=np.float64)
            translation_vector = np.array(params['tvecs'], dtype=np.float64)
            
            # Store calibration parameters
            self.camera_params[cam_id] = {
                'camera_matrix': camera_matrix,
                'dist_coeffs': dist_coeffs,
                'rotation_vector': rotation_vector,
                'translation_vector': translation_vector,
                'calib_file': calib_file_path,
                'calib_type': calib_type
            }
            
            print(f"  ☑️ Found file ({calib_type}) for camera {cam_id}")
            return True
            
        except Exception as e:
            print(f"  ❗ Error loading calibration for camera {cam_id}: {e}. Skipped.")
            return False
    
    def _build_projection_matrix_for_camera(self, cam_id):
        """
        Build and store projection matrix for a specific camera.
        
        Args:
            cam_id (int): Camera ID
        """
        if cam_id not in self.camera_params:
            return
        
        params = self.camera_params[cam_id]
        projection_matrix = build_projection_matrix(
            params['camera_matrix'],
            params['rotation_vector'],
            params['translation_vector']
        )
        self.projection_matrices[cam_id] = projection_matrix
    
    def get_camera_params(self, cam_id):
        """
        Get calibration parameters for a specific camera.
        
        Args:
            cam_id (int): Camera ID
            
        Returns:
            dict: Calibration parameters or None if not found
        """
        return self.camera_params.get(cam_id, None)
    
    def get_projection_matrix(self, cam_id):
        """
        Get projection matrix for a specific camera.
        
        Args:
            cam_id (int): Camera ID
            
        Returns:
            np.ndarray: Projection matrix (3x4) or None if not found
        """
        return self.projection_matrices.get(cam_id, None)
    
    def get_camera_ids(self):
        """
        Get list of all loaded camera IDs.
        
        Returns:
            list: Sorted list of camera IDs
        """
        return sorted(self.camera_params.keys())
    
    def has_camera(self, cam_id):
        """
        Check if calibration exists for a specific camera.
        
        Args:
            cam_id (int): Camera ID
            
        Returns:
            bool: True if camera calibration is loaded
        """
        return cam_id in self.camera_params
    
    def get_all_projection_matrices(self):
        """
        Get all projection matrices as a dictionary.
        
        Returns:
            dict: Dictionary mapping camera_id to projection matrix
        """
        return self.projection_matrices.copy()


def build_projection_matrix(camera_matrix, rotation_vector, translation_vector):
    """
    Build projection matrix P from camera intrinsic and extrinsic parameters.
    
    The projection matrix P = K [R | t] transforms 3D world coordinates to 2D image coordinates.
    
    Args:
        camera_matrix (np.ndarray): Camera intrinsic matrix K (3x3)
        rotation_vector (np.ndarray): Rotation vector in Rodrigues format (3x1)
        translation_vector (np.ndarray): Translation vector (3x1)
        
    Returns:
        np.ndarray: Projection matrix P (3x4)
    """
    # Convert rotation vector (Rodrigues) to rotation matrix (3x3)
    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    
    # Combine rotation matrix and translation vector to form extrinsic matrix [R | t] (3x4)
    extrinsic_matrix = np.hstack((rotation_matrix, translation_vector.reshape(-1, 1)))
    
    # Projection matrix P = K * [R | t]
    projection_matrix = np.dot(camera_matrix, extrinsic_matrix)
    
    return projection_matrix


def load_camera_calibration_params(calib_dir):
    """
    Convenience function to load camera calibration parameters.
    
    Args:
        calib_dir (str): Path to the directory containing camera calibration data
        
    Returns:
        dict: Dictionary mapping camera_id to calibration parameters
    """
    calibrator = CameraCalibrator(calib_dir)
    return calibrator.load_all_cameras()


# Example usage
if __name__ == "__main__":
    # Example path - adjust as needed
    calib_dir = "data/camera_data"
    
    if os.path.exists(calib_dir):
        print("=" * 70)
        print("Loading Camera Calibrations")
        print("=" * 70)
        
        calibrator = CameraCalibrator(calib_dir)
        camera_params = calibrator.load_all_cameras()
        
        print("\n" + "=" * 70)
        print("Calibration Summary")
        print("=" * 70)
        print(f"Loaded cameras: {calibrator.get_camera_ids()}")
        
        # Show details for each camera
        for cam_id in calibrator.get_camera_ids():
            params = calibrator.get_camera_params(cam_id)
            proj_matrix = calibrator.get_projection_matrix(cam_id)
            
            print(f"\nCamera {cam_id}:")
            print(f"  Calibration type: {params['calib_type']}")
            print(f"  Camera matrix shape: {params['camera_matrix'].shape}")
            print(f"  Distortion coeffs shape: {params['dist_coeffs'].shape}")
            print(f"  Projection matrix shape: {proj_matrix.shape}")
            print(f"  Projection matrix:\n{proj_matrix}")
    else:
        print(f"❗ Calibration directory not found at: {calib_dir}")
