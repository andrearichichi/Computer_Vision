import json
import os
import numpy as np

"""
Data loader for COCO format annotations with keypoints.
This module provides utilities to load and organize COCO dataset annotations,
specifically designed for multi-camera pose estimation tasks.
"""


class COCODataLoader:
    """
    A data loader for COCO format annotations with pose keypoints.
    Organizes annotations by frame and camera for multi-view pose estimation.
    """
    
    def __init__(self, json_path):
        """
        Initialize the COCO data loader.
        
        Args:
            json_path (str): Path to the COCO annotations JSON file
        """
        self.json_path = json_path
        self.coco_data = None
        self.annotations_by_frame_cam = {}
        self.keypoint_names = []
        self.skeleton_bones = []
        self.person_cat_id = -1
        
    def load(self):
        """
        Load and organize the COCO annotations.
        
        Returns:
            tuple: (annotations_by_frame_cam, keypoint_names, skeleton_bones)
        """
        # Load JSON file
        self.coco_data = self._load_json_file()
        if self.coco_data is None:
            return {}, [], []
        
        # Extract category information
        self._extract_category_info()
        
        # Process annotations
        self._process_annotations()
        
        # NOTE: Corrections disabled - using raw annotations
        # self._apply_corrections()
        
        return self.annotations_by_frame_cam, self.keypoint_names, self.skeleton_bones
    
    def _load_json_file(self):
        """
        Load JSON file from disk.
        
        Returns:
            dict: Parsed JSON data or None if error occurs
        """
        if not os.path.exists(self.json_path):
            print(f"❗ Error: File not found at {self.json_path}")
            return None
        
        try:
            with open(self.json_path, 'r') as f:
                data = json.load(f)
            print(f"☑️ Successfully loaded {self.json_path}")
            return data
        except Exception as e:
            print(f"❗ Error loading JSON file: {e}")
            return None
    
    def _extract_category_info(self):
        """
        Extract person category information including keypoint names and skeleton.
        """
        for category in self.coco_data.get('categories', []):
            if category.get('name') == 'person':
                self.person_cat_id = category['id']
                self.keypoint_names = category.get('keypoints', [])
                
                # Convert skeleton indices from 1-based to 0-based
                skeleton_raw = category.get('skeleton', [])
                self.skeleton_bones = [[s[0]-1, s[1]-1] for s in skeleton_raw]
                break
        
        if self.person_cat_id == -1:
            print("❗ Error: 'person' category not found in annotations")
        else:
            print(f"☑️ Found {len(self.keypoint_names)} keypoints and {len(self.skeleton_bones)} skeleton connections")
    
    def _process_annotations(self):
        """
        Process all annotations and organize them by frame and camera.
        """
        if self.person_cat_id == -1:
            return
        
        # Create image lookup dictionary
        image_info = {img['id']: img for img in self.coco_data.get('images', [])}
        
        processed_count = 0
        skipped_count = 0
        
        for annotation in self.coco_data.get('annotations', []):
            # Only process person annotations with keypoints
            if annotation.get('category_id') != self.person_cat_id:
                continue
            if 'keypoints' not in annotation:
                continue
            
            img_id = annotation.get('image_id')
            img_data = image_info.get(img_id)
            
            if not img_data:
                skipped_count += 1
                continue
            
            # Parse filename to extract camera and frame information
            file_name = img_data.get('file_name', '')
            camera_id, frame_number = self._parse_filename(file_name)
            
            if camera_id is None or frame_number is None:
                skipped_count += 1
                continue
            
            # Initialize frame dictionary if needed
            if frame_number not in self.annotations_by_frame_cam:
                self.annotations_by_frame_cam[frame_number] = {}
            
            # Extract keypoints in (x, y, visibility) format
            keypoints_flat = annotation['keypoints']
            points_2d = np.array(keypoints_flat).reshape(-1, 3)  # Shape: (N_keypoints, 3)
            
            # Store annotation data
            self.annotations_by_frame_cam[frame_number][camera_id] = {
                'points_2d': points_2d,
                'img_dims': (img_data.get('height'), img_data.get('width')),
                'img_path': os.path.join(os.path.dirname(self.json_path), file_name)
            }
            processed_count += 1
        
        print(f"☑️ Processed {processed_count} annotations")
        if skipped_count > 0:
            print(f"⚠️ Skipped {skipped_count} annotations")
    
    def _parse_filename(self, file_name):
        """
        Parse filename to extract camera ID and frame number.
        Expected format: 'out[camera_id]_frame_[frame_number]_...'
        
        Args:
            file_name (str): Image filename
            
        Returns:
            tuple: (camera_id, frame_number) or (None, None) if parsing fails
        """
        try:
            parts = file_name.split('_')
            
            # Check format: out[ID]_frame_[NUM]_...
            if len(parts) < 3:
                return None, None
            if not parts[0].startswith('out'):
                return None, None
            if parts[1] != 'frame':
                return None, None
            
            # Extract camera ID (remove 'out' prefix)
            camera_id_str = parts[0][3:]
            camera_id = int(camera_id_str)
            
            # Extract frame number
            frame_number_str = parts[2]
            frame_number = int(frame_number_str)
            
            return camera_id, frame_number
            
        except (ValueError, IndexError) as e:
            print(f"⚠️ Failed to parse filename '{file_name}': {e}")
            return None, None
    
    def _apply_corrections(self):
        """
        Apply known annotation corrections (e.g., left-right swaps in specific cameras).
        """
        if not self.keypoint_names:
            return
        
        # Define keypoint pairs that may need swapping
        swap_pairs = self._get_swap_pairs()
        if not swap_pairs:
            return
        
        # Cameras known to have left-right annotation issues
        problematic_cameras = [5, 13]
        
        corrections_made = 0
        
        for frame_id, frame_data in self.annotations_by_frame_cam.items():
            for cam_id, cam_data in frame_data.items():
                if cam_id not in problematic_cameras:
                    continue
                
                # Make a copy to avoid modifying during iteration
                points_2d = cam_data['points_2d'].copy()
                
                # Swap left-right keypoint pairs
                for right_idx, left_idx in swap_pairs:
                    if right_idx < len(points_2d) and left_idx < len(points_2d):
                        # Swap the keypoints
                        temp = points_2d[right_idx].copy()
                        points_2d[right_idx] = points_2d[left_idx].copy()
                        points_2d[left_idx] = temp
                        corrections_made += 1
                
                # Update with corrected points
                cam_data['points_2d'] = points_2d
        
        if corrections_made > 0:
            print(f"☑️ Applied {corrections_made} keypoint corrections in cameras {problematic_cameras}")
    
    def _apply_corrections_smart(self):
        """
        Smart correction: detect and fix only frames that actually need left-right swap.
        Uses cross-view consistency to determine if annotations are swapped.
        """
        if not self.keypoint_names:
            return
        
        swap_pairs = self._get_swap_pairs()
        if not swap_pairs:
            return
        
        # Cameras that might have issues
        check_cameras = [5, 13]
        corrections_made = 0
        frames_corrected = []
        
        for frame_id, frame_data in self.annotations_by_frame_cam.items():
            for cam_id in check_cameras:
                if cam_id not in frame_data:
                    continue
                
                cam_data = frame_data[cam_id]
                points_2d = cam_data['points_2d']
                
                # Check if this annotation needs correction by comparing with other cameras
                needs_swap = self._detect_swap_needed(frame_id, cam_id, points_2d)
                
                if needs_swap:
                    # Apply swap
                    points_2d_copy = points_2d.copy()
                    for right_idx, left_idx in swap_pairs:
                        if right_idx < len(points_2d_copy) and left_idx < len(points_2d_copy):
                            temp = points_2d_copy[right_idx].copy()
                            points_2d_copy[right_idx] = points_2d_copy[left_idx].copy()
                            points_2d_copy[left_idx] = temp
                            corrections_made += 1
                    
                    cam_data['points_2d'] = points_2d_copy
                    frames_corrected.append((frame_id, cam_id))
        
        if corrections_made > 0:
            print(f"☑️ Applied {corrections_made} smart corrections to {len(frames_corrected)} camera views")
    
    def _detect_swap_needed(self, frame_id, cam_id, points_2d):
        """
        Detect if left-right swap is needed for this annotation.
        Uses heuristic: compare hip and shoulder X-coordinates.
        
        For cameras 5 and 13, if person is facing camera properly,
        we expect specific left-right relationships based on camera position.
        """
        try:
            rhip_idx = self.keypoint_names.index('RHip')
            lhip_idx = self.keypoint_names.index('LHip')
            rshoulder_idx = self.keypoint_names.index('RShoulder')
            lshoulder_idx = self.keypoint_names.index('LShoulder')
        except ValueError:
            return False
        
        rhip = points_2d[rhip_idx]
        lhip = points_2d[lhip_idx]
        rshoulder = points_2d[rshoulder_idx]
        lshoulder = points_2d[lshoulder_idx]
        
        # Check visibility
        if rhip[2] < 0.5 or lhip[2] < 0.5 or rshoulder[2] < 0.5 or lshoulder[2] < 0.5:
            return False
        
        # For camera 13: person typically faces camera, so anatomical right should be on left side of image
        # For camera 5: similar but from different angle
        
        # Simple heuristic: if RHip and LHip are more than 50 pixels apart,
        # and RShoulder/LShoulder show same pattern, likely needs swap
        hip_diff = lhip[0] - rhip[0]
        shoulder_diff = lshoulder[0] - rshoulder[0]
        
        # If both differences have same sign and are significant, probably correct
        # If they have opposite signs or are inconsistent, might need swap
        
        if cam_id == 13:
            # For camera 13, expect RHip.x > LHip.x (right hip on right side of image)
            # If we see RHip.x < LHip.x significantly, it's swapped
            needs_swap = hip_diff > 10  # LHip is to the right of RHip -> swapped
        elif cam_id == 5:
            # For camera 5, similar logic
            needs_swap = hip_diff < -10  # RHip is significantly to the right of LHip -> swapped
        else:
            needs_swap = False
        
        return needs_swap
    
    def _get_swap_pairs(self):
        """
        Get indices of keypoint pairs that need to be swapped (left-right).
        
        Returns:
            list: List of tuples (right_idx, left_idx)
        """
        try:
            pairs = [
                ('RHip', 'LHip'),
                ('RKnee', 'LKnee'),
                ('RAnkle', 'LAnkle'),
                ('RFoot', 'LFoot'),
                ('RShoulder', 'LShoulder'),
                ('RElbow', 'LElbow'),
                ('RHand', 'LHand')
            ]
            
            swap_pairs = []
            for right_name, left_name in pairs:
                try:
                    right_idx = self.keypoint_names.index(right_name)
                    left_idx = self.keypoint_names.index(left_name)
                    swap_pairs.append((right_idx, left_idx))
                except ValueError:
                    continue
            
            return swap_pairs
            
        except Exception as e:
            print(f"⚠️ Error getting swap pairs: {e}")
            return []
    
    def get_frame_ids(self):
        """
        Get list of all frame IDs in the dataset.
        
        Returns:
            list: Sorted list of frame IDs
        """
        return sorted(self.annotations_by_frame_cam.keys())
    
    def get_camera_ids(self, frame_id):
        """
        Get list of camera IDs available for a specific frame.
        
        Args:
            frame_id (int): Frame number
            
        Returns:
            list: Sorted list of camera IDs for this frame
        """
        if frame_id not in self.annotations_by_frame_cam:
            return []
        return sorted(self.annotations_by_frame_cam[frame_id].keys())
    
    def get_annotation(self, frame_id, camera_id):
        """
        Get annotation data for a specific frame and camera.
        
        Args:
            frame_id (int): Frame number
            camera_id (int): Camera ID
            
        Returns:
            dict: Annotation data with 'points_2d', 'img_dims', 'img_path' or None
        """
        if frame_id not in self.annotations_by_frame_cam:
            return None
        if camera_id not in self.annotations_by_frame_cam[frame_id]:
            return None
        return self.annotations_by_frame_cam[frame_id][camera_id]


def load_coco_annotations(json_path):
    """
    Convenience function to load COCO annotations.
    
    Args:
        json_path (str): Path to COCO annotations JSON file
        
    Returns:
        tuple: (annotations_by_frame_cam, keypoint_names, skeleton_bones)
    """
    loader = COCODataLoader(json_path)
    return loader.load()


# Example usage
if __name__ == "__main__":
    # Example path - adjust as needed
    json_path = "data/annotations/_annotations.coco.json"
    
    if os.path.exists(json_path):
        print("=" * 60)
        print("Loading COCO annotations...")
        print("=" * 60)
        
        loader = COCODataLoader(json_path)
        annotations, keypoints, skeleton = loader.load()
        
        print("\n" + "=" * 60)
        print("Dataset Summary")
        print("=" * 60)
        print(f"Total frames: {len(annotations)}")
        print(f"Keypoints: {keypoints}")
        print(f"Skeleton connections: {len(skeleton)}")
        
        if annotations:
            frame_id = loader.get_frame_ids()[0]
            cam_ids = loader.get_camera_ids(frame_id)
            print(f"\nExample - Frame {frame_id}:")
            print(f"  Available cameras: {cam_ids}")
            
            if cam_ids:
                cam_id = cam_ids[0]
                ann = loader.get_annotation(frame_id, cam_id)
                print(f"  Camera {cam_id} keypoints shape: {ann['points_2d'].shape}")
                print(f"  Image dimensions: {ann['img_dims']}")
    else:
        print(f"❗ Annotations file not found at: {json_path}")
