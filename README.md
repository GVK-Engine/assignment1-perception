# Assignment 1: Semantic Landmark Extraction and Classification
**RAS 598 Mobile Robotics — Spring 2026**

## Overview
A ROS2 perception pipeline that detects and classifies colored cylinders
from RGBD point cloud data using RANSAC and geometric fitting.

## Pipeline Architecture
```
Raw PointCloud2
      ↓
  Box Filter        → crop workspace
      ↓
Voxel Downsample   → 2cm grid
      ↓
 Plane RANSAC      → remove floor/ceiling
      ↓
Normal Estimation  → SVD on k-neighbors
      ↓
Euclidean Cluster  → group objects
      ↓
Cylinder RANSAC    → fit cylinders
      ↓
 HSV Labeling      → classify color
      ↓
  MarkerArray      → publish to RViz
```

## Results

### Bag 0 — Single green cylinder
- Detects green cylinder consistently every frame ✅

### Bag 1 — Robot moving, multiple cylinders  
- Detects red, blue, green as robot moves ✅

### Bag 2 — Three cylinders (BONUS)
- Detects blue, pink, green simultaneously ✅
- Pink cylinder = bonus point ✅

## How to Run
```bash
# Terminal 1 - Play bag
ros2 bag play rgbd_bag_0/rgbd_bag_0_0.mcap --loop --rate 0.5

# Terminal 2 - Static TF
ros2 run tf2_ros static_transform_publisher \
  0 0 0 0 0 0 world oakd_rgb_camera_optical_frame

# Terminal 3 - Run node
ros2 run assignment1 cylinder_processor

# Terminal 4 - Visualize
rviz2 -d Assignment1.rviz
```

## Topics
| Topic | Type | Description |
|-------|------|-------------|
| `/pipeline/stage0_box` | PointCloud2 | Box filtered cloud |
| `/pipeline/stage3_candidates` | PointCloud2 | Floor removed cloud |
| `/viz/detections` | MarkerArray | Cylinder markers |

## Color Detection (HSV Thresholds)
| Color | Hue Range | Notes |
|-------|-----------|-------|
| Red | 0-20°, 330-360° | Wraps around 0° |
| Green | 40-165° | Main target color |
| Blue | 165-260° | Cyan-blue range |
| Pink | 300-330° | Bonus cylinder |