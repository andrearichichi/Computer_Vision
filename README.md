# Computer Vision Project - Multi-Camera 3D Pose Estimation

## Project Organization

```
Computer_Vision/
│
├── data/                          # Data files
│   ├── annotations/               # COCO format annotations
│   │   ├── _annotations.coco.json           # Original annotations (192 frames)
│   │   └── _annotations_rectified.coco.json # Rectified (undistorted)
│   ├── camera_data/               # Camera calibration data
│   │   ├── cam_2/, cam_5/, cam_8/, cam_13/ # Calibration per camera
│   └── videos/                    # Video data
│       ├── original/              # Original distorted videos
│       │   ├── out2.mp4
│       │   └── out8.mp4
│       └── rectified/             # Undistorted videos
│           ├── out2.mp4
│           └── out8.mp4
│
├── utils/                         # Shared utility modules
│   ├── __init__.py
│   ├── camera_calibration.py     # Camera calibration utilities
│   ├── coco_data_loader.py       # COCO annotations loader
│   └── pose_triangulation.py     # DLT triangulation implementation
│
├── task2_triangulation/           # Task 2: Rectification & Triangulation
│   ├── rectify_annotations.py    # Undistort 2D keypoints
│   ├── rectify_videos.py         # Undistort video frames
│   └── render_skeleton_video.py  # Generate 3D skeleton video
│
├── task2a_evaluation/             # Task 2a: 2D Evaluation
│   ├── evaluate_2d.py             # Compute reprojection errors (MPJPE, MSE)
│   └── test_camera_pairs.py      # Test all camera combinations
│
├── task3_alignment/               # Task 3: Temporal Alignment with MoCap
│   ├── explore_mocap.py           # Explore MoCap data structure
│   └── align_mocap.py             # Find temporal alignment
│
├── task3a_evaluation/             # Task 3a: 3D Evaluation with MoCap
│   └── evaluate_3d.py             # Compute 3D MPJPE against ground truth
│
├── outputs/                       # Generated outputs
│   ├── task2/
│   │   └── skeleton_video.mp4    # 3D skeleton visualization
│   ├── task2a/
│   │   ├── evaluation_2d_results.json  # 2D reprojection metrics
│   │   └── evaluation_2d_plots.png     # 2D error plots
│   ├── task3/
│   │   ├── temporal_alignment.json     # Frame mapping RGB↔MoCap
│   │   └── temporal_alignment.png      # Alignment visualization
│   └── task3a/
│       ├── evaluation_3d_results.json  # 3D MPJPE metrics
│       └── evaluation_3d_plots.png     # 3D error distribution
│
├── mocap_export_simple.mat        # MoCap ground truth data
├── report.tex                     # LaTeX report
├── venv/                          # Python virtual environment
└── README.md                      # This file

```

## Setup

```bash
# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install numpy scipy matplotlib opencv-python imageio
```

## How to Run

### Task 1: Manual Annotations ✅

- **Status**: Completed
- **Output**: 192 annotations (48 frames × 4 cameras) in COCO format
- **File**: `data/annotations/_annotations.coco.json`

### Task 2: Triangulation and Video Rendering ✅

1. **Rectify videos** (apply lens undistortion):

   ```bash
   source venv/bin/activate
   python task2_triangulation/rectify_videos.py
   ```

   Outputs: `data/videos/rectified/out2.mp4`, `out8.mp4`

2. **Rectify annotations**:

   ```bash
   python task2_triangulation/rectify_annotations.py
   ```

   Output: `data/annotations/_annotations_rectified.coco.json`

3. **Render 3D skeleton video**:
   ```bash
   python task2_triangulation/render_skeleton_video.py
   ```
   Output: `outputs/task2/skeleton_video.mp4`

### Task 2a: 2D Evaluation ✅

1. **Evaluate reprojection errors**:

   ```bash
   python task2a_evaluation/evaluate_2d.py
   ```

   Outputs:

   - `outputs/task2a/evaluation_2d_results.json`
   - `outputs/task2a/evaluation_2d_plots.png`

2. **Test camera pair combinations** (optional):
   ```bash
   python task2a_evaluation/test_camera_pairs.py
   ```

### Task 3: Temporal Alignment ✅

**Align RGB video with MoCap ground truth**:

```bash
python task3_alignment/align_mocap.py
```

Outputs:

- `outputs/task3/temporal_alignment.json` (frame mappings)
- `outputs/task3/temporal_alignment.png` (motion energy plot)

### Task 3a: 3D Evaluation ✅

**Compare 3D poses with MoCap**:

```bash
python task3a_evaluation/evaluate_3d.py
```

Outputs:

- `outputs/task3a/evaluation_3d_results.json` (MPJPE 3D)
- `outputs/task3a/evaluation_3d_plots.png` (error distributions)

## Key Results

### Task 1 - Annotations

- **Frames annotated**: 192 (48 frames × 4 cameras)
- **Keypoints per person**: 18 (COCO format)
- **Cameras**: 2, 5, 8, 13

### Task 2 - Triangulation

- **Selected camera pair**: Cameras 2 and 8
- **Video rectification**: Lens undistortion applied to 100 frames each
- **3D skeleton video**: Successfully generated

### Task 2a - 2D Evaluation

- **MPJPE (2D reprojection)**: 10.12 ± 1.15 pixels
- **MSE**: 125.69 ± 24.19 pixels²
- **Camera pair [2,8]**: Best geometry (MPJPE 10.12 px)
- **Camera pair [2,13]**: MPJPE 61.74 px
- **Camera pair [8,13]**: MPJPE 1454 px ❌
- **Camera pair [2,5]**: MPJPE 5430 px ❌

### Task 3 - Temporal Alignment

- **MoCap frames**: 12000 total
- **RGB frames**: 48 frames
- **Temporal offset**: 29 frames
- **Alignment method**: Motion energy peak detection

### Task 3a - 3D Evaluation

- **3D MPJPE**: 7837.30 ± 235.36 mm
- **Note**: Large error due to coordinate system mismatch (MoCap global vs. triangulated relative coordinates)
- **Frames evaluated**: 48
- **Joints evaluated**: 16 (mapped between COCO and MoCap)

## Technical Details

### Camera Calibration

- **Method**: Zhang's calibration with checkerboard
- **Intrinsics**: Camera matrix K (3×3), distortion coefficients (5 params)
- **Extrinsics**: Rotation and translation vectors

### Triangulation

- **Algorithm**: Direct Linear Transform (DLT) using SVD
- **Cameras used**: 2 and 8 (optimal baseline)
- **Coordinate undistortion**: Applied before triangulation

### MoCap Integration

- **Format**: MATLAB .mat file
- **Joints**: 24 MoCap joints
- **Mapping**: 16 joints successfully mapped to COCO keypoints
- **Alignment**: Motion energy-based temporal synchronization

## Report

Compile LaTeX report:

```bash
pdflatex report.tex
pdflatex report.tex  # Run twice for references
```

## Notes

- All scripts use relative paths from their location
- Virtual environment (`venv/`) must be activated before running scripts
- Rectified annotations must be generated before triangulation
- MoCap coordinate system requires calibration/alignment for accurate 3D comparison
