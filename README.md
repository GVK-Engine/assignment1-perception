# 🤖 Assignment 1: Semantic Landmark Extraction & Classification
### RAS 598 · Mobile Robotics · Arizona State University 

> **A real-time 3D perception pipeline that teaches a robot to *see* and *understand* its environment — detecting and classifying colored cylinders from raw depth camera data using pure NumPy implementations of RANSAC, SVD, and geometric fitting.**

---

## 📸 Demo Screenshots

> <img width="1920" height="1080" alt="Cylinders" src="https://github.com/user-attachments/assets/431845af-4909-4eb4-8196-47be488cb41b" />


> <img width="1920" height="1080" alt="Cylinders 2" src="https://github.com/user-attachments/assets/747622a8-5308-4308-b5bb-71b534f81ba2" />


> ![Cylinder Green](https://github.com/user-attachments/assets/0355e08f-f331-4d84-880a-b7dfdedb4118)



> <img width="1920" height="1080" alt="Detected" src="https://github.com/user-attachments/assets/8a4ee09b-2b92-4970-8068-3a27d6d6de8d" />

---

## 🎬 Demo Video

[![Cylinder Detection Demo](https://img.youtube.com/vi/U9rgNs6AdEQ/maxresdefault.jpg)](https://www.youtube.com/watch?v=U9rgNs6AdEQ)

> 🎥 Click the thumbnail above to watch the full pipeline demo - showing real-time detection of pink, blue, and green cylinders in RViz!


---

## 🧠 What This Does

Raw point clouds from an OAK-D Lite depth camera contain hundreds of thousands of noisy, unstructured 3D points. This pipeline transforms that chaos into **semantic meaning** - in real time, it answers:

- *"How many cylinders are in front of the robot?"*
- *"Where exactly are they located?"*
- *"What color are they?"*

This is the foundation of **semantic mapping** - a core capability for autonomous robots navigating real environments.

---

## 🏗️ Pipeline Architecture

```
┌─────────────────────────────────────────────────────────┐
│                  RAW POINTCLOUD2                        │
│              /oakd/points  (~300k points)               │
└─────────────────────┬───────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────┐
│  TASK 0A: BOX FILTER                                    │
│  Crop to robot workspace [-1.0, 1.0] x [-0.1, 0.8] m  │
│  Publishes → /pipeline/stage0_box                       │
└─────────────────────┬───────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────┐
│  TASK 0B: VOXEL DOWNSAMPLING                            │
│  2cm grid · np.add.reduceat for speed                   │
│  Reduces ~50k points to ~3k points                      │
└─────────────────────┬───────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────┐
│  TASK 1: PLANE RANSAC                                   │
│  Removes floor + ceiling + table surfaces               │
│  Runs 3x · Y-axis normal constraint                     │
│  Publishes → /pipeline/stage3_candidates                │
└─────────────────────┬───────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────┐
│  NORMAL ESTIMATION (SVD)                                │
│  KDTree k=15 neighbors per point                        │
│  np.linalg.svd → smallest eigenvector = normal          │
└─────────────────────┬───────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────┐
│  TASK 2: EUCLIDEAN CLUSTERING                           │
│  KDTree radius search · 6cm threshold                   │
│  Sorted by size · keeps best candidates                 │
└─────────────────────┬───────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────┐
│  TASK 3: CYLINDER RANSAC                                │
│  Sample 2 normals → axis = cross product                │
│  Perpendicular distance to axis ≈ 5.5cm radius          │
│  400 iterations · 50 inlier threshold                   │
└─────────────────────┬───────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────┐
│  TASK 4: HSV COLOR LABELING                             │
│  Average inlier RGB → custom rgb_to_hsv()               │
│  Classifies: Red · Green · Blue · Pink (bonus!)         │
└─────────────────────┬───────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────┐
│  ROS OUTPUT                                             │
│  MarkerArray → /viz/detections                          │
│  Colored cylinder markers in RViz                       │
└─────────────────────────────────────────────────────────┘
```

---

## 📦 Results on Each Bag

### 🟢 Bag 0 - Single Green Cylinder
> ![Cylinder Green](https://github.com/user-attachments/assets/0355e08f-f331-4d84-880a-b7dfdedb4118)

| Metric | Value |
|--------|-------|
| Cylinder detected | ✅ Yes |
| Color classified | ✅ Green |
| Consistency | 100% every frame |
| Marker visible | ✅ Yes |

---

### 🔴🔵🟢 Bag 1 - Robot Moving Around Multiple Cylinders
> <img width="1920" height="1080" alt="Cylinders 2" src="https://github.com/user-attachments/assets/747622a8-5308-4308-b5bb-71b534f81ba2" />

| Metric | Value |
|--------|-------|
| Colors detected | ✅ Red, Blue, Green |
| Behavior | Changes as robot moves — correct! |
| Multi-cylinder frames | ✅ Up to 3 simultaneously |

---

### 🩷🔵🟢 Bag 2 - Three Static Cylinders (BONUS)
> <img width="1920" height="1080" alt="Cylinders" src="https://github.com/user-attachments/assets/431845af-4909-4eb4-8196-47be488cb41b" />



| Metric | Value |
|--------|-------|
| All 3 cylinders | ✅ Simultaneously detected |
| Pink cylinder | ✅ **BONUS POINT** |
| Colors | Blue + Pink + Green |

---

## 🛠️ Technical Implementation

### Why RANSAC for planes?
The lab floor, ceiling, and table are the dominant surfaces in the scene. RANSAC (Random Sample Consensus) robustly fits a plane model even with noisy data - it randomly samples 3 points, fits a plane, then counts how many other points agree. After 150 iterations, the plane with the most inliers wins.

### Why SVD for normals?
For each point, we find its 15 nearest neighbors and form a 15×3 matrix of centered coordinates. SVD decomposes this matrix - the right singular vector corresponding to the **smallest** singular value points in the direction of **least variance**, which is exactly the surface normal.

### Why cross product for cylinder axis?
A cylinder's surface normals all point radially outward - perpendicular to the axis. If we take two surface normals `n1` and `n2` from different sides of the cylinder, their cross product `n1 × n2` points along the cylinder axis. Elegant and computationally cheap.

---

## 🎨 Color Classification (HSV Thresholds)

```python
def classify_color(h, s, v):
    if v < 0.08:                          → unknown (too dark)
    if h < 20 or h >= 330 and s > 0.20:  → RED
    if s < 0.10:                          → unknown (too grey)
    if 15 ≤ h < 40 and s > 0.10:        → PINK  (bonus!)
    if 300 ≤ h < 330:                    → PINK
    if 40 ≤ h < 165:                     → GREEN
    if 165 ≤ h < 260:                    → BLUE
    if 260 ≤ h < 300:                    → PINK
```

> **Key insight:** Red is checked BEFORE the saturation filter because real-world red cylinders under lab lighting can appear desaturated. Pink uses a low saturation threshold (0.10) because the physical pink cylinder has muted colors (HSV: h=335, s=0.17 measured from actual bag data).

---

## 🚀 How to Run

### Prerequisites
```bash
# Set simulation environment
set-ros-env sim
# Close all terminals, open fresh ones
```

### Launch (4 terminals)

**Terminal 1 — Play bag:**
```bash
source /opt/ros/jazzy/setup.bash
ros2 bag play ~/Downloads/perception_rosbags/rgbd_bag_0/rgbd_bag_0_0.mcap \
  --loop --rate 0.5
```

**Terminal 2 — Static TF:**
```bash
source /opt/ros/jazzy/setup.bash
ros2 run tf2_ros static_transform_publisher \
  0 0 0 0 0 0 world oakd_rgb_camera_optical_frame
```

**Terminal 3 — Run node:**
```bash
source /opt/ros/jazzy/setup.bash
source ~/ros2_ws/install/setup.bash
ros2 run assignment1 cylinder_processor
```

**Terminal 4 — RViz:**
```bash
source /opt/ros/jazzy/setup.bash
rviz2 -d ~/Assignment1.rviz
```

---

## 📡 ROS Topics

| Topic | Message Type | Description |
|-------|-------------|-------------|
| `/oakd/points` | `sensor_msgs/PointCloud2` | Raw input from OAK-D camera |
| `/pipeline/stage0_box` | `sensor_msgs/PointCloud2` | After box filter |
| `/pipeline/stage3_candidates` | `sensor_msgs/PointCloud2` | After floor removal |
| `/viz/detections` | `visualization_msgs/MarkerArray` | Final cylinder markers |

---

## ⚙️ Configuration Parameters

```python
voxel_size      = 0.02    # 2cm voxel grid
floor_dist      = 0.03    # 3cm plane inlier threshold  
normal_thresh   = 0.90    # Y-axis alignment for floor detection
cyl_radius      = 0.055   # 5.5cm expected cylinder radius
cyl_radius_tol  = 0.020   # ±2cm tolerance
cyl_axis_thresh = 0.85    # Vertical axis alignment threshold
min_cyl_inliers = 50      # Minimum points to confirm a cylinder
cluster_dist    = 0.06    # 6cm clustering radius
min_cluster_sz  = 40      # Minimum cluster size
```

---

## 📋 Technical Constraints Met

| Constraint | Status |
|-----------|--------|
| Pure NumPy geometric logic | ✅ |
| No Open3D / PCL / scikit-learn | ✅ |
| Only cKDTree from SciPy | ✅ |
| Custom rgb_to_hsv() implementation | ✅ |
| RANSAC from first principles | ✅ |
| SVD normals with np.linalg.svd | ✅ |
---

## 👤 Author

**Vamshikrishna Gadde**  
MS Robotics & Autonomous Systems  
Arizona State University  
