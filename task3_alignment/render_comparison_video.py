"""
Task 3 - Side-by-side comparison video: RGB Triangulated vs MoCap

Creates a video showing:
- Left: 3D skeleton from RGB triangulation
- Right: 3D skeleton from MoCap ground truth

Both are temporally aligned to demonstrate correct synchronization.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import scipy.io
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from pathlib import Path
import imageio

from utils.coco_data_loader import COCODataLoader
from utils.camera_calibration import CameraCalibrator
from utils.pose_triangulation import Triangulator
from scipy.spatial.transform import Rotation


# Output settings
FRAME_DIR = "../tmp_comparison_frames"
OUT_VIDEO = "../outputs/task3/comparison_video.mp4"
FPS = 10

# Joint mapping: RGB keypoint name -> MoCap segment name
# Used for Procrustes alignment
# RGB keypoints: ['Hips', 'RHip', 'RKnee', 'RAnkle', 'RFoot', 'LHip', 'LKnee', 'LAnkle', 'LFoot', 
#                 'Spine', 'Neck', 'Head', 'RShoulder', 'RElbow', 'RHand', 'LShoulder', 'LElbow', 'LHand']
# MoCap: Hips, Spine, Spine1, Spine2, Neck, Head, LeftShoulder, LeftArm, LeftForeArm, LeftForeArmRoll, LeftHand,
#        RightShoulder, RightArm, RightForeArm, RightForeArmRoll, RightHand, LeftUpLeg, LeftLeg, LeftFoot, 
#        LeftToeBase, RightUpLeg, RightLeg, RightFoot, RightToeBase
JOINT_MAPPING = {
    'Head': 'Head',
    'Neck': 'Neck',
    'RShoulder': 'RightArm',      # Shoulder joint is at Arm, not Shoulder (clavicle)
    'LShoulder': 'LeftArm',       # Shoulder joint is at Arm, not Shoulder (clavicle)
    'RElbow': 'RightForeArm',      # Elbow is at ForeArm joint
    'LElbow': 'LeftForeArm',       # Elbow is at ForeArm joint
    'RHand': 'RightHand',
    'LHand': 'LeftHand',
    'RHip': 'RightUpLeg',
    'LHip': 'LeftUpLeg',
    'RKnee': 'RightLeg',
    'LKnee': 'LeftLeg',
    'RAnkle': 'RightFoot',         # Ankle maps to Foot joint
    'LAnkle': 'LeftFoot',          # Ankle maps to Foot joint
    'RFoot': 'RightToeBase',       # Foot tip maps to ToeBase
    'LFoot': 'LeftToeBase',        # Foot tip maps to ToeBase
    'Hips': 'Hips',
    'Spine': 'Spine2',             # RGB Spine is more like Spine2 in MoCap
}

# Skeleton connections for visualization
# COCO skeleton (18 joints)
COCO_SKELETON = [
    (0, 1), (0, 5),           # Hips -> RHip, LHip
    (1, 2), (2, 3), (3, 4),   # Right leg
    (5, 6), (6, 7), (7, 8),   # Left leg
    (0, 9), (9, 10), (10, 11),# Spine -> Neck -> Head
    (10, 12), (12, 13), (13, 14),  # Right arm
    (10, 15), (15, 16), (16, 17),  # Left arm
]

# MoCap skeleton connections (based on segment labels)
MOCAP_SKELETON_NAMES = [
    ('Hips', 'Spine'), ('Spine', 'Spine1'), ('Spine1', 'Spine2'),
    ('Spine2', 'Neck'), ('Neck', 'Head'),
    ('Neck', 'LeftShoulder'), ('LeftShoulder', 'LeftArm'),
    ('LeftArm', 'LeftForeArm'), ('LeftForeArm', 'LeftHand'),
    ('Neck', 'RightShoulder'), ('RightShoulder', 'RightArm'),
    ('RightArm', 'RightForeArm'), ('RightForeArm', 'RightHand'),
    ('Hips', 'LeftUpLeg'), ('LeftUpLeg', 'LeftLeg'),
    ('LeftLeg', 'LeftFoot'), ('LeftFoot', 'LeftToeBase'),
    ('Hips', 'RightUpLeg'), ('RightUpLeg', 'RightLeg'),
    ('RightLeg', 'RightFoot'), ('RightFoot', 'RightToeBase'),
]


def umeyama_alignment(X, Y, with_scale=True):
    """
    Estimate a rigid or similarity transform (Umeyama) that aligns X to Y.
    X, Y: arrays of shape (N, 3) - source and target points
    with_scale: if True, include isotropic scale in the transform.
    Returns (s, R, t) such that Y ≈ s * R @ X.T + t
    """
    N, dim = X.shape
    # Compute centroids
    muX, muY = X.mean(axis=0), Y.mean(axis=0)
    Xc, Yc = X - muX, Y - muY
    # Covariance matrix
    SXY = (Yc.T @ Xc) / N
    # SVD decomposition
    U, Dv, Vt = np.linalg.svd(SXY)
    # Reflection correction if needed
    S_mat = np.eye(dim)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S_mat[-1, -1] = -1
    # Rotation
    R = U @ S_mat @ Vt
    # Scale (optional)
    if with_scale:
        varX = (Xc**2).sum() / N
        s = np.trace(np.diag(Dv) @ S_mat) / varX
    else:
        s = 1.0
    # Translation
    t = muY - s * (R @ muX)
    return s, R, t


def apply_procrustes_transform(points, s, R, t):
    """Apply Procrustes transformation: Y = s * R @ X + t"""
    return (s * R @ points.T).T + t


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def compute_procrustes_transform(source_points, target_points):
    """
    Compute optimal rotation, scale, and translation to align source to target.
    Uses Procrustes analysis.
    
    Returns: rotation_matrix (3x3), scale (float), translation (3,)
    """
    # Filter out NaN points
    valid = ~(np.isnan(source_points).any(axis=1) | np.isnan(target_points).any(axis=1))
    if valid.sum() < 3:
        return np.eye(3), 1.0, np.zeros(3)
    
    src = source_points[valid]
    tgt = target_points[valid]
    
    # Center both point sets
    src_centroid = np.mean(src, axis=0)
    tgt_centroid = np.mean(tgt, axis=0)
    
    src_centered = src - src_centroid
    tgt_centered = tgt - tgt_centroid
    
    # Compute scale
    src_scale = np.sqrt(np.sum(src_centered ** 2))
    tgt_scale = np.sqrt(np.sum(tgt_centered ** 2))
    scale = tgt_scale / src_scale if src_scale > 1e-6 else 1.0
    
    # Normalize
    src_normalized = src_centered / src_scale if src_scale > 1e-6 else src_centered
    tgt_normalized = tgt_centered / tgt_scale if tgt_scale > 1e-6 else tgt_centered
    
    # Compute rotation using SVD
    H = src_normalized.T @ tgt_normalized
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    
    # Handle reflection
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    
    # Compute translation
    translation = tgt_centroid - scale * (R @ src_centroid)
    
    return R, scale, translation


def apply_procrustes_transform(points, R, scale, translation):
    """Apply rotation, scale, and translation to points."""
    transformed = points.copy()
    # Handle NaN points
    valid = ~np.isnan(points).any(axis=1)
    transformed[valid] = scale * (points[valid] @ R.T) + translation
    return transformed


def get_corresponding_points(rgb_pose, mocap_pose, rgb_keypoint_names, mocap_labels):
    """
    Extract corresponding points from RGB and MoCap poses based on JOINT_MAPPING.
    Returns two arrays of same shape (N_matched, 3).
    """
    rgb_points = []
    mocap_points = []
    
    for rgb_name, mocap_name in JOINT_MAPPING.items():
        if rgb_name in rgb_keypoint_names and mocap_name in mocap_labels:
            rgb_idx = rgb_keypoint_names.index(rgb_name)
            mocap_idx = mocap_labels.index(mocap_name)
            
            rgb_pt = rgb_pose[rgb_idx]
            mocap_pt = mocap_pose[mocap_idx]
            
            rgb_points.append(rgb_pt)
            mocap_points.append(mocap_pt)
    
    return np.array(rgb_points), np.array(mocap_points)


def apply_mocap_transform(points, scale=1.0, translate=(0, 0, 0)):
    """Apply scale and translation to MoCap points to align with RGB."""
    transformed = points.copy()
    transformed = transformed * scale
    transformed[:, 0] += translate[0]
    transformed[:, 1] += translate[1]
    transformed[:, 2] += translate[2]
    return transformed


def rotate_90_degrees_right(points):
    """
    Rotate points 90 degrees to the right (clockwise when viewed from above).
    This is a rotation around the Z axis by -90 degrees.
    x' = y, y' = -x, z' = z
    """
    rotated = points.copy()
    rotated[:, 0] = points[:, 1]   # x' = y
    rotated[:, 1] = -points[:, 0]  # y' = -x
    # z stays the same
    return rotated


def normalize_pose(points, hips_idx=0, head_idx=11, mirror_x=False, rotate_right_90=False, fixed_scale=None):
    """
    Normalize pose: center at hips (X,Y) and feet (Z), optionally scale.
    Returns normalized points and whether normalization succeeded.
    
    Args:
        mirror_x: If True, flip the X axis (needed for RGB-MoCap alignment)
        rotate_right_90: If True, rotate 90 degrees to the right (for MoCap)
        fixed_scale: If provided, use this scale factor instead of computing from hips-head
    """
    valid = ~np.isnan(points).any(axis=1)
    if not valid.any():
        return points, False
    
    # Center X,Y at hips (index 0), Z at minimum (feet level)
    valid_points = points[valid]
    if valid[hips_idx]:
        center_xy = points[hips_idx, :2]  # X, Y from hips
    else:
        center_xy = valid_points[:, :2].mean(axis=0)
    
    center_z = valid_points[:, 2].min()  # Z from lowest point (feet)
    
    centered = points.copy()
    centered[:, 0] -= center_xy[0]
    centered[:, 1] -= center_xy[1]
    centered[:, 2] -= center_z
    
    # Rotate 90 degrees to the right if needed (for MoCap skeleton alignment)
    if rotate_right_90:
        centered = rotate_90_degrees_right(centered)
    
    # Mirror X axis if needed (RGB coordinate system is mirrored vs MoCap)
    if mirror_x:
        centered[:, 0] = -centered[:, 0]
    
    # Scale
    if fixed_scale is not None:
        # Use provided fixed scale
        centered = centered * fixed_scale
    elif valid[hips_idx] and valid[head_idx]:
        # Scale by hips-head distance
        scale = np.linalg.norm(centered[head_idx] - centered[hips_idx])
        if scale > 1e-6:
            centered = centered / scale * 400  # Normalize to 400 units torso height
    
    return centered, True


def draw_skeleton_3d(ax, points, skeleton, color='blue', title='', fixed_limits=None):
    """Draw a 3D skeleton on the given axis."""
    ax.clear()
    
    # Check for valid points
    valid = ~np.isnan(points).any(axis=1)
    if not valid.any():
        ax.set_title(f"{title}\n(No valid points)")
        return
    
    # Draw bones
    for (i, j) in skeleton:
        if i < len(points) and j < len(points) and valid[i] and valid[j]:
            p1, p2 = points[i], points[j]
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], 
                   color=color, linewidth=2.5, alpha=0.9)
    
    # Draw joints
    valid_points = points[valid]
    ax.scatter(valid_points[:, 0], valid_points[:, 1], valid_points[:, 2],
              c='red', s=50, edgecolors='black', linewidths=0.5, zorder=5)
    
    # Set axis properties
    ax.set_xlabel('X', fontsize=10)
    ax.set_ylabel('Y', fontsize=10)
    ax.set_zlabel('Z (height)', fontsize=10)
    ax.set_title(title, fontsize=12, fontweight='bold')
    
    # Use fixed limits for consistent view across frames
    if fixed_limits is not None:
        ax.set_xlim(fixed_limits[0])
        ax.set_ylim(fixed_limits[1])
        ax.set_zlim(fixed_limits[2])
    else:
        # Set equal aspect ratio - centered at origin
        max_range = 500  # Fixed range for normalized poses
        ax.set_xlim(-max_range, max_range)
        ax.set_ylim(-max_range, max_range)
        ax.set_zlim(-max_range, max_range)


def draw_overlapped_skeletons_3d(ax, rgb_points, rgb_skeleton, mocap_points, mocap_skeleton, title='', fixed_limits=None):
    """Draw two skeletons overlapped on the same axis."""
    ax.clear()
    
    # Draw RGB skeleton (blue)
    rgb_valid = ~np.isnan(rgb_points).any(axis=1)
    for (i, j) in rgb_skeleton:
        if i < len(rgb_points) and j < len(rgb_points) and rgb_valid[i] and rgb_valid[j]:
            p1, p2 = rgb_points[i], rgb_points[j]
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], 
                   color='dodgerblue', linewidth=3, alpha=0.9, label='RGB' if i == 0 else '')
    
    # Draw RGB joints
    if rgb_valid.any():
        valid_rgb = rgb_points[rgb_valid]
        ax.scatter(valid_rgb[:, 0], valid_rgb[:, 1], valid_rgb[:, 2],
                  c='blue', s=60, edgecolors='white', linewidths=1, zorder=5)
    
    # Draw MoCap skeleton (green)
    mocap_valid = ~np.isnan(mocap_points).any(axis=1)
    for (i, j) in mocap_skeleton:
        if i < len(mocap_points) and j < len(mocap_points) and mocap_valid[i] and mocap_valid[j]:
            p1, p2 = mocap_points[i], mocap_points[j]
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], 
                   color='forestgreen', linewidth=2, alpha=0.8, label='MoCap' if i == 0 else '')
    
    # Draw MoCap joints
    if mocap_valid.any():
        valid_mocap = mocap_points[mocap_valid]
        ax.scatter(valid_mocap[:, 0], valid_mocap[:, 1], valid_mocap[:, 2],
                  c='green', s=40, edgecolors='white', linewidths=0.5, zorder=4)
    
    # Set axis properties
    ax.set_xlabel('X', fontsize=10)
    ax.set_ylabel('Y', fontsize=10)
    ax.set_zlabel('Z (height)', fontsize=10)
    ax.set_title(title, fontsize=12, fontweight='bold')
    
    # Use fixed limits for consistent view across frames
    if fixed_limits is not None:
        ax.set_xlim(fixed_limits[0])
        ax.set_ylim(fixed_limits[1])
        ax.set_zlim(fixed_limits[2])
    else:
        max_range = 500  # Centered at origin
        ax.set_xlim(-max_range, max_range)
        ax.set_ylim(-max_range, max_range)
        ax.set_zlim(-max_range, max_range)


def extract_mocap_pose(pos, labels, frame_idx):
    """Extract MoCap pose at given frame as (N, 3) array."""
    # pos shape: (3, 24, T)
    pose = np.zeros((len(labels), 3))
    for j in range(len(labels)):
        pose[j, 0] = pos[0, j, frame_idx]  # X
        pose[j, 1] = pos[1, j, frame_idx]  # Y
        pose[j, 2] = pos[2, j, frame_idx]  # Z
    return pose


def get_mocap_skeleton_indices(labels):
    """Convert named skeleton to index-based skeleton."""
    label_to_idx = {name: i for i, name in enumerate(labels)}
    skeleton = []
    for (name1, name2) in MOCAP_SKELETON_NAMES:
        if name1 in label_to_idx and name2 in label_to_idx:
            skeleton.append((label_to_idx[name1], label_to_idx[name2]))
    return skeleton


def main():
    print("=" * 70)
    print("TASK 3 - Side-by-Side Comparison Video")
    print("RGB Triangulated vs MoCap Ground Truth")
    print("=" * 70)
    
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    # === 1. Load temporal alignment ===
    print("\n[1/5] Loading temporal alignment...")
    alignment_file = os.path.join(base_dir, 'outputs', 'task3', 'temporal_alignment.json')
    with open(alignment_file, 'r') as f:
        alignment = json.load(f)
    
    frame_mapping = {int(k): int(v) for k, v in alignment['frame_mapping'].items()}
    print(f"  ✓ Correlation score: {alignment['correlation_score']:.4f}")
    print(f"  ✓ MoCap start frame: {alignment['mocap_start_frame']}")
    
    # === 2. Load and triangulate RGB poses ===
    print("\n[2/5] Loading RGB triangulated poses...")
    
    loader = COCODataLoader(os.path.join(base_dir, "data/annotations/_annotations_rectified.coco.json"))
    annotations, keypoint_names, skeleton_bones = loader.load()
    
    calibrator = CameraCalibrator(os.path.join(base_dir, "data/camera_data"))
    calibrator.load_all_cameras()
    
    triangulator = Triangulator()
    selected_cameras = [2, 8]
    
    rgb_poses = {}
    for frame_id in sorted(loader.get_frame_ids()):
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
            rgb_poses[frame_id] = triangulator.triangulate_pose(
                keypoints_views, projection_matrices_views
            )
    
    print(f"  ✓ Triangulated {len(rgb_poses)} RGB frames")
    
    # === 3. Load MoCap data ===
    print("\n[3/5] Loading MoCap data...")
    
    mocap_file = os.path.join(base_dir, "data/mocap_data/mocap_data.mat")
    mat = scipy.io.loadmat(mocap_file, struct_as_record=False, squeeze_me=True)
    
    nick_data = mat['Nick_2']
    pos = nick_data.Skeletons.PositionData  # Shape: (3, 24, 12000)
    mocap_labels = np.asarray(nick_data.Skeletons.SegmentLabels).astype(str).tolist()
    mocap_skeleton = get_mocap_skeleton_indices(mocap_labels)
    
    # Get MoCap Hips and Head indices for normalization
    mocap_hips_idx = mocap_labels.index('Hips')
    mocap_head_idx = mocap_labels.index('Head')
    
    print(f"  ✓ MoCap joints: {len(mocap_labels)}")
    print(f"  ✓ MoCap skeleton bones: {len(mocap_skeleton)}")
    
    # === 4. Compute global Procrustes alignment ===
    print("\n[4/6] Computing optimal MoCap-to-RGB transformation...")
    
    # Collect all corresponding points across all frames to compute a global transformation
    all_rgb_points = []
    all_mocap_points = []
    
    rgb_frame_ids = sorted(rgb_poses.keys())
    for rgb_frame in rgb_frame_ids:
        if rgb_frame not in frame_mapping:
            continue
        
        mocap_frame = frame_mapping[rgb_frame]
        rgb_pose = rgb_poses[rgb_frame]
        mocap_pose = extract_mocap_pose(pos, mocap_labels, mocap_frame)
        
        # Get corresponding points
        rgb_pts, mocap_pts = get_corresponding_points(
            rgb_pose, mocap_pose, keypoint_names, mocap_labels
        )
        
        all_rgb_points.append(rgb_pts)
        all_mocap_points.append(mocap_pts)
    
    # Stack all points
    all_rgb_stacked = np.vstack(all_rgb_points)
    all_mocap_stacked = np.vstack(all_mocap_points)
    
    # Compute global Procrustes transformation
    R_global, scale_global, t_global = compute_procrustes_transform(
        all_mocap_stacked, all_rgb_stacked
    )
    
    print(f"  ✓ Global scale: {scale_global:.4f}")
    print(f"  ✓ Global translation: [{t_global[0]:.1f}, {t_global[1]:.1f}, {t_global[2]:.1f}]")
    
    # Convert rotation matrix to Euler angles for display
    try:
        euler = Rotation.from_matrix(R_global).as_euler('xyz', degrees=True)
        print(f"  ✓ Global rotation (Euler XYZ): [{euler[0]:.1f}°, {euler[1]:.1f}°, {euler[2]:.1f}°]")
    except:
        pass
    
    # === 5. Render comparison frames ===
    print("\n[5/6] Rendering comparison frames...")
    
    frame_dir = os.path.join(base_dir, FRAME_DIR.lstrip('../'))
    ensure_dir(frame_dir)
    
    # Clean old frames
    for f in Path(frame_dir).glob("*.png"):
        f.unlink()
    
    # Fixed limits for consistent view
    fixed_limits = [(-800, 800), (-800, 800), (-200, 1000)]
    
    # Render each frame
    frame_paths = []
    rgb_frame_ids = sorted(rgb_poses.keys())
    
    for idx, rgb_frame in enumerate(rgb_frame_ids):
        if rgb_frame not in frame_mapping:
            continue
        
        mocap_frame = frame_mapping[rgb_frame]
        
        # Get poses
        rgb_pose = rgb_poses[rgb_frame]
        mocap_pose = extract_mocap_pose(pos, mocap_labels, mocap_frame)
        
        # Apply Procrustes transformation to MoCap to align with RGB
        mocap_pose_aligned = apply_procrustes_transform(mocap_pose, R_global, scale_global, t_global)
        
        # Calculate scale factor from RGB (use this for both to keep same scale)
        rgb_valid = ~np.isnan(rgb_pose).any(axis=1)
        if rgb_valid[0] and rgb_valid[11]:  # hips and head
            rgb_torso = np.linalg.norm(rgb_pose[11] - rgb_pose[0])
            common_scale = 400.0 / rgb_torso if rgb_torso > 1e-6 else 1.0
        else:
            common_scale = 1.0
        
        # Normalize RGB pose (center at hips for visualization)
        rgb_pose_norm, rgb_ok = normalize_pose(rgb_pose, hips_idx=0, head_idx=11, mirror_x=False, rotate_right_90=False, fixed_scale=common_scale)
        
        # Also normalize the aligned MoCap for visualization (use same scale!)
        mocap_pose_norm, mocap_ok = normalize_pose(mocap_pose_aligned, hips_idx=mocap_hips_idx, head_idx=mocap_head_idx, mirror_x=False, rotate_right_90=False, fixed_scale=common_scale)
        
        # Create figure with three 3D subplots
        fig = plt.figure(figsize=(20, 8))
        
        # Left: RGB triangulated (normalized)
        ax1 = fig.add_subplot(131, projection='3d')
        draw_skeleton_3d(
            ax1, rgb_pose_norm, COCO_SKELETON, 
            color='dodgerblue',
            title=f'RGB Triangulated\nFrame {rgb_frame}',
            fixed_limits=fixed_limits
        )
        ax1.view_init(elev=20, azim=135)
        
        # Center: MoCap (transformed and normalized)
        ax2 = fig.add_subplot(132, projection='3d')
        draw_skeleton_3d(
            ax2, mocap_pose_norm, mocap_skeleton,
            color='forestgreen', 
            title=f'MoCap (Procrustes aligned)\nFrame {mocap_frame}',
            fixed_limits=fixed_limits
        )
        ax2.view_init(elev=20, azim=135)
        
        # Right: Overlapped comparison
        ax3 = fig.add_subplot(133, projection='3d')
        draw_overlapped_skeletons_3d(
            ax3, rgb_pose_norm, COCO_SKELETON,
            mocap_pose_norm, mocap_skeleton,
            title='Overlapped\n(Blue=RGB, Green=MoCap)',
            fixed_limits=fixed_limits
        )
        ax3.view_init(elev=20, azim=135)
        
        # Add main title with time info
        time_sec = (idx / 12)  # Time at 12fps (video frame rate)
        fig.suptitle(
            f'Temporal Alignment | Time: {time_sec:.2f}s | Scale: {scale_global:.3f}',
            fontsize=14, fontweight='bold', y=0.98
        )
        
        plt.tight_layout()
        
        # Save frame
        out_path = os.path.join(frame_dir, f"frame_{idx:04d}.png")
        plt.savefig(out_path, dpi=100, bbox_inches='tight', 
                   facecolor='white', edgecolor='none')
        plt.close(fig)
        
        frame_paths.append(out_path)
        
        if (idx + 1) % 10 == 0 or idx == len(rgb_frame_ids) - 1:
            print(f"    Rendered {idx + 1}/{len(rgb_frame_ids)} frames")
    
    # === 5. Create video ===
    print("\n[6/6] Creating comparison video...")
    
    out_video_path = os.path.join(base_dir, OUT_VIDEO.lstrip('../'))
    ensure_dir(os.path.dirname(out_video_path))
    
    writer = imageio.get_writer(out_video_path, fps=FPS)
    try:
        for p in frame_paths:
            img = imageio.imread(p)
            writer.append_data(img)
    finally:
        writer.close()
    
    print(f"  ✓ Saved video: {out_video_path}")
    print(f"  ✓ Duration: {len(frame_paths) / FPS:.1f} seconds @ {FPS} FPS")
    
    print("\n" + "=" * 70)
    print("VIDEO COMPLETE!")
    print("=" * 70)


if __name__ == "__main__":
    main()
