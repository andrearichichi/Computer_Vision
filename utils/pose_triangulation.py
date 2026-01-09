import numpy as np
import cv2
from scipy.optimize import least_squares
from itertools import combinations
from typing import Dict, List, Tuple, Optional

"""Utilities for multi-view triangulation, refinement, and light smoothing."""


class Triangulator:
    """Multi-view triangulation system for 3D pose reconstruction."""
    
    def __init__(self, camera_quality: Optional[Dict[int, float]] = None):
        """
        Initialize the triangulator.
        
        Args:
            camera_quality (dict, optional): Dictionary mapping camera_id to quality scores
                                            (lower is better, based on reprojection errors)
        """
        if camera_quality is None:
            self.camera_quality = {
                2: 12.66,   # Best quality
                13: 18.70,
                8: 16.83,
                5: 23.00    # Lowest quality
            }
        else:
            self.camera_quality = camera_quality
        
        min_error = min(self.camera_quality.values())
        self.camera_weights = {
            cam_id: min_error / (1e-6 + error)
            for cam_id, error in self.camera_quality.items()
        }
    
    def triangulate_point_svd(self, points_2d: List[np.ndarray], 
                             projection_matrices: List[np.ndarray]) -> np.ndarray:
        """
        Triangulate a single 3D point from multiple 2D views using SVD.
        
        Args:
            points_2d (list): List of 2D points (x, y) from different views
            projection_matrices (list): List of projection matrices (3x4) for each view
            
        Returns:
            np.ndarray: 3D point (3,) or NaN if triangulation fails
        """
        A = []
        for (x, y), P in zip(points_2d, projection_matrices):
            # Build linear equation system: x*P[2] - P[0] = 0, y*P[2] - P[1] = 0
            A.append(x * P[2] - P[0])
            A.append(y * P[2] - P[1])
        
        A = np.array(A)
        
        if A.shape[0] < 4:
            return np.array([np.nan, np.nan, np.nan])
        
        _, _, Vt = np.linalg.svd(A)
        X = Vt[-1]
        
        if X[3] == 0:  # Avoid division by zero
            return np.array([np.nan, np.nan, np.nan])
        
        X = X / X[3]
        return X[:3]
    
    def triangulate_point_robust(self, points_2d: List[np.ndarray], 
                                 projection_matrices: List[np.ndarray]) -> np.ndarray:
        """
        Robust triangulation with geometric validation and outlier rejection.
        
        Args:
            points_2d (list): List of 2D points from different views
            projection_matrices (list): List of projection matrices for each view
            
        Returns:
            np.ndarray: Triangulated 3D point (3,)
        """
        if len(points_2d) < 2:
            return np.array([np.nan, np.nan, np.nan])
        
        result = self.triangulate_point_svd(points_2d, projection_matrices)
        
        if np.any(np.isnan(result)):
            return result
        
        all_positive_depth = True
        for P in projection_matrices:
            depth = P[2, :3] @ result + P[2, 3]
            if depth <= 0:
                all_positive_depth = False
                break
        
        # If point is behind any camera, try outlier rejection
        if not all_positive_depth and len(points_2d) > 2:
            best_result = None
            min_reproj_error = float('inf')
            
            for cam_indices in combinations(range(len(points_2d)), min(len(points_2d), 3)):
                if len(cam_indices) < 2:
                    continue
                
                subset_points = [points_2d[i] for i in cam_indices]
                subset_matrices = [projection_matrices[i] for i in cam_indices]
                
                candidate = self.triangulate_point_svd(subset_points, subset_matrices)
                if np.any(np.isnan(candidate)):
                    continue
                
                total_error = 0
                valid_projections = 0
                
                for i, P in enumerate(subset_matrices):
                    projected_hom = P @ np.append(candidate, 1)
                    if projected_hom[2] > 0:  # Positive depth
                        projected_2d = projected_hom[:2] / projected_hom[2]
                        error = np.linalg.norm(projected_2d - subset_points[i])
                        total_error += error
                        valid_projections += 1
                
                if valid_projections > 0:
                    avg_error = total_error / valid_projections
                    if avg_error < min_reproj_error:
                        min_reproj_error = avg_error
                        best_result = candidate
            
            if best_result is not None:
                return best_result
        
        return result
    
    def triangulate_pose(self, keypoints_views: Dict[int, np.ndarray], 
                        projection_matrices_views: Dict[int, np.ndarray]) -> np.ndarray:
        """
        Triangulate a complete 3D pose from multiple views with intelligent camera selection.
        
        Args:
            keypoints_views (dict): Dictionary mapping camera_id to keypoints array (N x 3) with (x, y, visibility)
            projection_matrices_views (dict): Dictionary mapping camera_id to projection matrix (3x4)
            
        Returns:
            np.ndarray: 3D pose with N keypoints (N x 3)
        """
        if not keypoints_views:
            return np.array([])
        
        first_cam_data = next(iter(keypoints_views.values()), None)
        if first_cam_data is None:
            return np.array([])
        
        n_keypoints = first_cam_data.shape[0]
        keypoints_3d = np.full((n_keypoints, 3), np.nan)
        
        for i in range(n_keypoints):
            available_views = []
            
            for cam_id, keypoints_in_view in keypoints_views.items():
                if keypoints_in_view.shape[0] > i:
                    quality = self.camera_quality.get(cam_id, 50.0)  # Default high penalty
                    available_views.append((quality, cam_id, keypoints_in_view[i, :2]))
            
            available_views.sort(key=lambda x: x[0])
            
            if len(available_views) < 2:
                continue
            
            selected_views = self._select_best_views(available_views)
            
            pts_2d = [view[2] for view in selected_views]
            projection_matrices = [projection_matrices_views[view[1]] for view in selected_views]
            
            keypoints_3d[i] = self.triangulate_point_robust(pts_2d, projection_matrices)
        
        return keypoints_3d
    
    def _select_best_views(self, available_views: List[Tuple]) -> List[Tuple]:
        """Select best camera views for triangulation based on quality."""
        if len(available_views) >= 4:
            worst_quality = available_views[-1][0]
            best_quality = available_views[0][0]
            
            if worst_quality > best_quality * 2.0:  # Twice as bad
                return available_views[:-1]  # Exclude worst
            else:
                return available_views
        
        elif len(available_views) == 3:
            worst_quality = available_views[-1][0]
            avg_quality = np.mean([v[0] for v in available_views[:-1]])
            
            if worst_quality > avg_quality * 1.8:  # 80% worse
                return available_views[:-1]
            else:
                return available_views
        
        else:
            # With 2 cameras, always use both
            return available_views
    
    def refine_pose_bundle(self, points_3d_init: np.ndarray, 
                          keypoints_views: Dict[int, np.ndarray],
                          calib_dict: Dict[int, dict],
                          max_iterations: int = 100) -> np.ndarray:
        """
        Refine 3D pose using bundle adjustment with robust outlier rejection.
        
        Args:
            points_3d_init (np.ndarray): Initial 3D pose (N x 3)
            keypoints_views (dict): Dictionary mapping camera_id to keypoints (N x 3)
            calib_dict (dict): Dictionary mapping camera_id to calibration parameters
            max_iterations (int): Maximum optimization iterations
            
        Returns:
            np.ndarray: Refined 3D pose (N x 3)
        """
        valid_keypoints = ~np.any(np.isnan(points_3d_init), axis=1)
        if not np.any(valid_keypoints):
            return points_3d_init
        
        x0 = points_3d_init.flatten()
        cams_in_use = [cid for cid in keypoints_views.keys() if cid in calib_dict]
        
        def residuals(x):
            pts3d = x.reshape(-1, 3)
            errs = []
            weights = []
            
            for cid in cams_in_use:
                kps2d_xyv = keypoints_views[cid]
                vis_mask = kps2d_xyv[:, 2] > 0
                
                if not np.any(vis_mask):
                    continue
                
                valid_and_visible = valid_keypoints & vis_mask
                if not np.any(valid_and_visible):
                    continue
                
                pts2d = kps2d_xyv[valid_and_visible, :2]
                
                try:
                    proj2d, _ = cv2.projectPoints(
                        pts3d[valid_and_visible],
                        calib_dict[cid]['rotation_vector'],
                        calib_dict[cid]['translation_vector'],
                        calib_dict[cid]['camera_matrix'],
                        calib_dict[cid]['dist_coeffs']
                    )
                    
                    reproj_error = (proj2d.squeeze() - pts2d).ravel()
                    
                    if len(reproj_error) > 4:
                        median_error = np.median(np.abs(reproj_error))
                        mad = np.median(np.abs(reproj_error - np.median(reproj_error)))
                        threshold = median_error + 3 * mad
                        outlier_mask = np.abs(reproj_error) < threshold
                        
                        if outlier_mask.any():
                            reproj_error = reproj_error[outlier_mask]
                    
                    cam_weight = self.camera_weights.get(cid, 0.5)
                    errs.append(reproj_error)
                    weights.extend([cam_weight] * len(reproj_error))
                    
                except Exception:
                    # Skip camera if projection fails
                    continue
            
            if not errs:
                return np.zeros(0)
            all_errs = np.concatenate(errs)
            all_weights = np.array(weights)
            return all_errs * np.sqrt(all_weights)
        
        initial_residuals = residuals(x0)
        if initial_residuals.size == 0:
            return points_3d_init
        
        try:
            res = least_squares(
                residuals,
                x0,
                method='lm',
                max_nfev=max_iterations,
                ftol=1e-12,    # Tight tolerance for precision
                xtol=1e-12,
                gtol=1e-12,
                diff_step=1e-8  # Small step for numerical derivatives
            )
            
            refined_pose = res.x.reshape(-1, 3)
            
            initial_error = np.mean(initial_residuals**2)
            final_residuals = residuals(res.x)
            final_error = np.mean(final_residuals**2) if final_residuals.size > 0 else initial_error
            
            if final_error > initial_error * 2.0:
                return points_3d_init
            
            return refined_pose
            
        except Exception:
            # If optimization fails, return initial result
            return points_3d_init


def apply_temporal_smoothing(all_poses_3d: Dict[int, np.ndarray], 
                            smoothing_window: int = 5) -> Dict[int, np.ndarray]:
    """Apply temporal smoothing to 3D poses across frames to reduce noise."""
    if smoothing_window % 2 == 0:
        smoothing_window += 1
    
    frame_ids = sorted(all_poses_3d.keys())
    
    if len(frame_ids) < smoothing_window:
        return all_poses_3d  # Not enough frames for smoothing
    
    n_frames = len(frame_ids)
    first_pose = next(iter(all_poses_3d.values()))
    n_keypoints = first_pose.shape[0]
    
    poses_array = np.full((n_frames, n_keypoints, 3), np.nan)
    for i, frame_id in enumerate(frame_ids):
        poses_array[i] = all_poses_3d[frame_id]
    
    smoothed_poses = poses_array.copy()
    half_window = smoothing_window // 2
    
    for kp_idx in range(n_keypoints):
        for coord_idx in range(3):  # x, y, z
            for frame_idx in range(half_window, n_frames - half_window):
                window_start = frame_idx - half_window
                window_end = frame_idx + half_window + 1
                window_data = poses_array[window_start:window_end, kp_idx, coord_idx]
                
                valid_mask = ~np.isnan(window_data)
                if valid_mask.sum() < 3:  # Need at least 3 valid points
                    continue
                
                # Weighted average with higher weight on center
                weights = np.ones(smoothing_window)
                weights[half_window] = 2.0  # Double weight for center frame
                
                valid_values = window_data[valid_mask]
                valid_weights = weights[valid_mask]
                
                smoothed_value = np.average(valid_values, weights=valid_weights)
                
                original_value = poses_array[frame_idx, kp_idx, coord_idx]
                if not np.isnan(original_value):
                    difference = abs(smoothed_value - original_value)
                    median_diff = np.median(np.abs(np.diff(valid_values)))
                    
                    if difference <= 3 * median_diff:
                        smoothed_poses[frame_idx, kp_idx, coord_idx] = smoothed_value
    
    smoothed_dict = {}
    for i, frame_id in enumerate(frame_ids):
        smoothed_dict[frame_id] = smoothed_poses[i]
    
    return smoothed_dict


# Convenience functions for backwards compatibility
def triangulate_point_svd(points_2d: List[np.ndarray], 
                         projection_matrices: List[np.ndarray]) -> np.ndarray:
    """Convenience function for basic SVD triangulation."""
    triangulator = Triangulator()
    return triangulator.triangulate_point_svd(points_2d, projection_matrices)


def triangulate_point_svd_robust(points_2d: List[np.ndarray], 
                                 projection_matrices: List[np.ndarray]) -> np.ndarray:
    """Convenience function for robust SVD triangulation."""
    triangulator = Triangulator()
    return triangulator.triangulate_point_robust(points_2d, projection_matrices)


def triangulate_pose_svd(keypoints_views: Dict[int, np.ndarray], 
                        projection_matrices_views: Dict[int, np.ndarray],
                        camera_quality: Optional[Dict[int, float]] = None) -> np.ndarray:
    """Convenience function for full pose triangulation."""
    triangulator = Triangulator(camera_quality)
    return triangulator.triangulate_pose(keypoints_views, projection_matrices_views)


def refine_pose_bundle(points_3d_init: np.ndarray, 
                      keypoints_views: Dict[int, np.ndarray],
                      calib_dict: Dict[int, dict],
                      max_iterations: int = 100) -> np.ndarray:
    """Convenience function for bundle adjustment."""
    triangulator = Triangulator()
    return triangulator.refine_pose_bundle(points_3d_init, keypoints_views, calib_dict, max_iterations)


# Example usage
if __name__ == "__main__":
    print("=" * 70)
    print("Triangulation Module - Example Usage")
    print("=" * 70)
    
    # Example: Create synthetic data
    np.random.seed(42)
    
    # Simulate a 3D point
    point_3d_true = np.array([1.0, 2.0, 5.0])
    
    # Simulate projection matrices for 3 cameras
    P1 = np.random.randn(3, 4)
    P2 = np.random.randn(3, 4)
    P3 = np.random.randn(3, 4)
    projection_matrices = [P1, P2, P3]
    
    # Project 3D point to 2D in each camera
    points_2d = []
    for P in projection_matrices:
        projected = P @ np.append(point_3d_true, 1)
        point_2d = (projected[:2] / projected[2]) + np.random.randn(2) * 0.01  # Add noise
        points_2d.append(point_2d)
    
    # Triangulate back to 3D
    print("\n1. Basic Triangulation")
    print("-" * 70)
    triangulator = Triangulator()
    reconstructed = triangulator.triangulate_point_svd(points_2d, projection_matrices)
    
    if not np.any(np.isnan(reconstructed)):
        error = np.linalg.norm(reconstructed - point_3d_true)
        print(f"Reconstruction error: {error:.6f}")
        print(f"Original point: {point_3d_true}")
        print(f"Reconstructed: {reconstructed}")
    
    print("\n✅ Triangulation module ready!")
