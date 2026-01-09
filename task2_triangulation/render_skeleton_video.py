import os
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import imageio

# Aggiungi il path della cartella utils
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'utils'))

import coco_data_loader
import camera_calibration
import pose_triangulation

"""
Render all frames as a 3D skeleton video.
Outputs: `skeleton_video.mp4` in outputs/task2/ and temporary frames in `../tmp_skel_frames/`.
"""

FRAME_DIR = "../tmp_skel_frames"
OUT_VIDEO = "../outputs/task2/skeleton_video.mp4"
FPS = 10


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def set_axes_equal(ax, X, Y, Z):
    """Set 3D plot axes to equal scale (works around Matplotlib limitations).
    X,Y,Z are arrays of coordinates used to compute ranges.
    """
    x_range = X.max() - X.min()
    y_range = Y.max() - Y.min()
    z_range = Z.max() - Z.min()
    max_range = max(x_range, y_range, z_range)
    
    # Scale factor to zoom out (larger = smaller skeleton)
    zoom_factor = 2.0

    mid_x = (X.max() + X.min()) * 0.5
    mid_y = (Y.max() + Y.min()) * 0.5
    mid_z = (Z.max() + Z.min()) * 0.5

    ax.set_xlim(mid_x - max_range*zoom_factor/2.0, mid_x + max_range*zoom_factor/2.0)
    ax.set_ylim(mid_y - max_range*zoom_factor/2.0, mid_y + max_range*zoom_factor/2.0)
    ax.set_zlim(mid_z - max_range*zoom_factor/2.0, mid_z + max_range*zoom_factor/2.0)
    try:
        ax.set_aspect('equal', adjustable='box')
    except Exception:
        pass


def draw_and_save_pose(pose_3d, skeleton_bones, keypoint_names, out_path, title=None):
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d')

    # valid points
    valid = ~np.isnan(pose_3d).any(axis=1)
    if not np.any(valid):
        plt.close(fig)
        return False

    pts = pose_3d.copy()

    # draw bones
    for (i, j) in skeleton_bones:
        if i < len(pts) and j < len(pts) and valid[i] and valid[j]:
            p1 = pts[i]
            p2 = pts[j]
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], color='tab:blue', linewidth=2)

    # draw keypoints
    ax.scatter(pts[valid, 0], pts[valid, 1], pts[valid, 2], c='red', s=40, edgecolors='black')

    # labels (small)
    if keypoint_names is not None:
        for idx, name in enumerate(keypoint_names):
            if idx < len(pts) and valid[idx]:
                p = pts[idx]
                ax.text(p[0], p[1], p[2], f"{idx}:{name}", fontsize=6, color='darkgreen')

    # equalize axes
    set_axes_equal(ax, pts[:, 0], pts[:, 1], pts[:, 2])

    # nicer labels
    ax.set_xlabel('X (mm)')
    ax.set_ylabel('Y (mm)')
    ax.set_zlabel('Z (mm)')
    if title:
        ax.set_title(title)

    # elev: elevation angle (lower = view from below)
    # azim: azimuth angle (rotation around z-axis, more negative = more left)
    ax.view_init(elev=20, azim=-120)
    
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


def main():
    print("Loading annotations and calibrations...")
    json_path = "../data/annotations/_annotations_rectified.coco.json"
    loader = coco_data_loader.COCODataLoader(json_path)
    annotations, keypoint_names, skeleton_bones = loader.load()

    calib_dir = "../data/camera_data"
    calibrator = camera_calibration.CameraCalibrator(calib_dir)
    camera_params = calibrator.load_all_cameras()

    frame_ids = loader.get_frame_ids()
    if not frame_ids:
        print("No frames found. Exiting.")
        return

    ensure_dir(FRAME_DIR)
    # clean frame dir
    for f in Path(FRAME_DIR).glob("*.png"):
        f.unlink()

    triangulator = pose_triangulation.Triangulator()

    frame_paths = []
    total = len(frame_ids)
    
    # Use cameras 2 and 8 (best reprojection error: 9.25px)
    selected_cameras = [2, 8]
    print(f"Using only cameras: {selected_cameras}\n")
    
    for k, frame_id in enumerate(frame_ids, start=1):
        print(f"Triangulating frame {frame_id} ({k}/{total})")
        cam_ids = loader.get_camera_ids(frame_id)
        
        # Filter to only use selected cameras
        cam_ids = [cid for cid in cam_ids if cid in selected_cameras]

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
            print("  Skipping (not enough cameras)")
            continue

        pose_3d = triangulator.triangulate_pose(keypoints_views, projection_matrices_views)

        # Use only DLT triangulation without bundle adjustment
        # to ensure consistency across all frames
        
        # choose which to draw (no refinement)
        out_name = f"frame_{frame_id:04d}.png"
        out_path = os.path.join(FRAME_DIR, out_name)
        title = f"Frame {frame_id}"
        ok = draw_and_save_pose(pose_3d, skeleton_bones, keypoint_names, out_path, title=title)
        if ok:
            frame_paths.append(out_path)

    if not frame_paths:
        print("No frames rendered. Exiting.")
        return

    # Create video with imageio
    print("Assembling video...")
    writer = imageio.get_writer(OUT_VIDEO, fps=FPS)
    try:
        for p in frame_paths:
            img = imageio.imread(p)
            writer.append_data(img)
    finally:
        writer.close()

    print(f"Saved video to {OUT_VIDEO}")
    print("Done.")


if __name__ == '__main__':
    main()
