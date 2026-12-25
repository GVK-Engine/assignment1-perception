# Cylinder Landmark Detection from Depth Point Clouds

A ROS 2 node that turns a raw depth-camera point cloud into labelled landmarks. It finds the colored cylinders in front of the robot, says where they are, and says what color each one is. No Open3D, no PCL, no scikit-learn. RANSAC, SVD normals and the HSV conversion are written by hand in NumPy, with SciPy's KD-tree as the only borrowed piece.

<img width="1920" height="1080" alt="Cylinders detected in RViz" src="https://github.com/user-attachments/assets/431845af-4909-4eb4-8196-47be488cb41b" />

![Detection run](assets/detection_run.gif)

*Cylinders appearing as markers in RViz while the recorded bag plays.*

[![Full pipeline demo](https://img.youtube.com/vi/U9rgNs6AdEQ/maxresdefault.jpg)](https://www.youtube.com/watch?v=U9rgNs6AdEQ)

## The problem

An OAK-D Lite produces around 300,000 points per frame. Most of them are floor, ceiling and table. The robot needs three answers: how many cylinders, where, and what color. That is the first step toward a semantic map.

## How it works

1. **Crop** the cloud to the robot's workspace.
2. **Voxel downsample** on a 2 cm grid, which takes about 50k points down to about 3k.
3. **Remove planes** with RANSAC, three passes, constrained to the vertical axis so floor, ceiling and tabletop go first.
4. **Estimate normals** by taking the smallest singular vector of each point's 15 nearest neighbours.
5. **Cluster** the remainder with a 6 cm radius search on a KD-tree.
6. **Fit cylinders** with RANSAC. Two surface normals give the axis through their cross product, and inliers must sit 5.5 cm from it.
7. **Label color** by averaging the inlier RGB and classifying in HSV. Red is tested before the saturation filter, because red under lab lighting often looks washed out.

Detections go out as a `MarkerArray` on `/viz/detections`, and each intermediate stage is published so it can be inspected in RViz.

## Results on the recorded bags

| Bag | Scene | Outcome |
|-----|-------|---------|
| 0 | One green cylinder | Detected and labelled green in every frame |
| 1 | Robot moving past several cylinders | Red, blue and green found, up to three in one frame |
| 2 | Three static cylinders | All three found at once, including the pink one |

![Single green cylinder](https://github.com/user-attachments/assets/0355e08f-f331-4d84-880a-b7dfdedb4118)

<img width="1920" height="1080" alt="Robot moving around several cylinders" src="https://github.com/user-attachments/assets/747622a8-5308-4308-b5bb-71b534f81ba2" />

<img width="1920" height="1080" alt="Final detections" src="https://github.com/user-attachments/assets/8a4ee09b-2b92-4970-8068-3a27d6d6de8d" />

More views of the markers in RViz. Each marker is a cylinder the pipeline found, colored by the label it assigned.

![Blue and green cylinders](assets/rviz_cylinders.jpg)

![Red, blue and green cylinders](assets/rviz_three_cylinders.jpg)

## Why these choices

- **RANSAC for planes.** The floor and table dominate the scene, and RANSAC ignores the noise on them.
- **SVD for normals.** The direction of least variance in a point's neighbourhood is the surface normal.
- **Cross product for the axis.** Normals on a cylinder point radially outward, so two of them from different sides span a plane whose perpendicular is the axis.

## Parameters

```python
voxel_size      = 0.02
floor_dist      = 0.03
cyl_radius      = 0.055   # plus or minus 0.02
cyl_axis_thresh = 0.85
min_cyl_inliers = 50
cluster_dist    = 0.06
min_cluster_sz  = 40
```

## Run it

```bash
ros2 bag play rgbd_bag_0_0.mcap --loop --rate 0.5
ros2 run tf2_ros static_transform_publisher 0 0 0 0 0 0 world oakd_rgb_camera_optical_frame
ros2 run assignment1 cylinder_processor
rviz2 -d Assignment1.rviz
```

Each command goes in its own terminal.

| Topic | Type | Role |
|-------|------|------|
| `/oakd/points` | PointCloud2 | Raw input |
| `/pipeline/stage0_box` | PointCloud2 | After the crop |
| `/pipeline/stage3_candidates` | PointCloud2 | After plane removal |
| `/viz/detections` | MarkerArray | Final cylinders |

## What I would fix next

- **Fixed parameters.** The radius, thresholds and voxel size are tuned for these cylinders and this lab lighting, and I make no claim they transfer to other objects or scenes.
- **Three bags only.** The results come from three recorded bags. I did not measure position error against a known ground truth, so there is no accuracy number here.
- **Hand-set color bins.** The HSV ranges were set by eye, and pink and red sit close together under bad lighting.

## Author

Vamshi Krishna Gadde, MS Robotics and Autonomous Systems, Arizona State University
