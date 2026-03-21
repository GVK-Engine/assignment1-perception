import numpy as np
from scipy.spatial import cKDTree

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2, PointField
from visualization_msgs.msg import Marker, MarkerArray


# ==========================================
# CONFIGURATION CLASS
# ==========================================
class PipelineConfig:
    def __init__(self):
        self.topic = '/oakd/points'

        # Voxel downsampling
        self.voxel_size = 0.02

        # Box filter - wide enough for all bags
        self.box_min = np.array([-1.0, -0.1,  0.2])
        self.box_max = np.array([ 1.0,  0.8,  2.5])

        # Plane RANSAC - Y is floor normal in OAK-D frame
        self.floor_dist    = 0.03
        self.target_normal = np.array([0.0, 1.0, 0.0])
        self.normal_thresh = 0.90

        # Cylinder RANSAC
        self.cyl_radius       = 0.055
        self.cyl_radius_tol   = 0.020
        self.cyl_axis_thresh  = 0.85
        self.cyl_inlier_dist  = 0.015
        self.max_cylinders    = 3
        self.min_cyl_inliers  = 50

        # Euclidean clustering
        self.cluster_dist     = 0.06
        self.min_cluster_size = 40


# ==========================================
# VISUALIZER CLASS
# ==========================================
class CylinderVisualizer:
    def __init__(self, publisher):
        self.pub_markers = publisher

    def create_cylinder_marker(self, center, radius, rgb, marker_id, frame_id):
        m = Marker()
        m.header.frame_id = frame_id
        m.id = marker_id
        m.type = Marker.CYLINDER
        m.action = Marker.ADD

        m.pose.position.x = float(center[0])
        m.pose.position.y = float(0.0)
        m.pose.position.z = float(center[2])

        # Rotate to stand upright
        m.pose.orientation.x = 0.7071
        m.pose.orientation.y = 0.0
        m.pose.orientation.z = 0.0
        m.pose.orientation.w = 0.7071

        m.scale.x = float(radius * 2.0)
        m.scale.y = float(radius * 2.0)
        m.scale.z = 0.4

        m.color.r = float(rgb[0])
        m.color.g = float(rgb[1])
        m.color.b = float(rgb[2])
        m.color.a = 0.8
        return m

    def publish_viz(self, cylinders, frame_id):
        ma = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        ma.markers.append(clear)
        for i, (model, rgb, name) in enumerate(cylinders):
            center, _, radius = model
            m = self.create_cylinder_marker(
                center, radius, rgb, 2000 + i, frame_id)
            ma.markers.append(m)
        self.pub_markers.publish(ma)


# ==========================================
# PIPELINE LOGIC
# ==========================================
class CylinderPipeline:
    def __init__(self, cfg: PipelineConfig):
        self.cfg    = cfg
        self.logger = None

    # ------------------------------------------------------------------
    # Color helpers
    # ------------------------------------------------------------------
    def rgb_to_hsv(self, r, g, b):
        """
        Converts RGB (0-1 range) to HSV.
        H: 0-360, S: 0-1, V: 0-1
        """
        mx = max(r, g, b)
        mn = min(r, g, b)
        df = mx - mn
        if mx == mn:
            h = 0.0
        elif mx == r:
            h = (60 * ((g - b) / df) + 360) % 360
        elif mx == g:
            h = (60 * ((b - r) / df) + 120) % 360
        else:
            h = (60 * ((r - g) / df) + 240) % 360
        s = 0.0 if mx == 0 else df / mx
        v = mx
        return h, s, v

    def classify_color(self, r, g, b):
        """
        Classify cylinder color using HSV thresholds.

        Real bag HSV values observed:
          green : h=97-100, s=0.20-0.25, v=0.55-0.60
          pink  : h=335-338, s=0.17-0.22, v=0.77-0.81
          blue  : h=200-240, s=0.30+,    v=0.40+
          red   : h=0-20 or h=340-360,   v=0.40+

        Returns (name, [R, G, B]) for visualization.
        """
        h, s, v = self.rgb_to_hsv(r, g, b)

        # Too dark = unknown
        if v < 0.08:
            return 'unknown', [0.5, 0.5, 0.5]

        # Red: check BEFORE saturation filter
        # Red wraps around 0/360 degrees
        if (h < 20) or (h >= 330 and s > 0.20):
            return 'red', [1.0, 0.1, 0.1]

        # Now apply saturation filter for remaining colors
        if s < 0.10:
            return 'unknown', [0.5, 0.5, 0.5]

        # Pink: low-saturation magenta/rose
        # Observed: h=335-338, s=0.17-0.22
        if (15 <= h < 40 and s > 0.10) or (300 <= h < 330):
            return 'pink', [1.0, 0.4, 0.7]

        # Green: h=40-165
        if 40 <= h < 165:
            return 'green', [0.1, 0.9, 0.1]

        # Blue/cyan: h=165-260
        if 165 <= h < 260:
            return 'blue', [0.1, 0.2, 1.0]

        # Purple/violet -> pink
        if 260 <= h < 300:
            return 'pink', [1.0, 0.4, 0.7]

        return 'unknown', [0.5, 0.5, 0.5]

    # ------------------------------------------------------------------
    # Task 0a - Box filter
    # ------------------------------------------------------------------
    def box_filter(self, pts, colors):
        """Keep only points inside XYZ bounding box."""
        mn = self.cfg.box_min
        mx = self.cfg.box_max
        mask = (
            (pts[:, 0] >= mn[0]) & (pts[:, 0] <= mx[0]) &
            (pts[:, 1] >= mn[1]) & (pts[:, 1] <= mx[1]) &
            (pts[:, 2] >= mn[2]) & (pts[:, 2] <= mx[2])
        )
        return pts[mask], colors[mask]

    # ------------------------------------------------------------------
    # Task 0b - Voxel downsampling
    # ------------------------------------------------------------------
    def downsample(self, pts, colors):
        """Voxel grid downsample - average points in each 2cm cube."""
        if len(pts) == 0:
            return pts, colors
        vs = self.cfg.voxel_size
        voxel_idx = np.floor(pts / vs).astype(np.int32)
        keys = (voxel_idx[:, 0].astype(np.int64) * 1_000_003 +
                voxel_idx[:, 1].astype(np.int64) * 1_009 +
                voxel_idx[:, 2].astype(np.int64))
        order         = np.argsort(keys)
        keys_sorted   = keys[order]
        pts_sorted    = pts[order]
        colors_sorted = colors[order]
        _, first_idx  = np.unique(keys_sorted, return_index=True)
        last_idx      = np.append(first_idx[1:], len(keys_sorted))
        vox_sum_pts    = np.add.reduceat(pts_sorted,    first_idx, axis=0)
        vox_sum_colors = np.add.reduceat(colors_sorted, first_idx, axis=0)
        vox_counts     = (last_idx - first_idx).reshape(-1, 1).astype(float)
        return vox_sum_pts / vox_counts, vox_sum_colors / vox_counts

    # ------------------------------------------------------------------
    # Normal estimation using SVD
    # ------------------------------------------------------------------
    def get_neighbors(self, pts, queries, k=15):
        if len(pts) < k:
            return None
        tree = cKDTree(pts)
        _, idxs = tree.query(queries, k=k)
        return idxs

    def estimate_normals(self, pts, k=15):
        """
        Estimate surface normals using SVD on local neighborhoods.
        Normal = eigenvector of smallest eigenvalue = last row of Vt.
        """
        if len(pts) < k:
            return np.zeros_like(pts)
        idxs = self.get_neighbors(pts, pts, k=k)
        if idxs is None:
            return np.zeros_like(pts)
        normals = np.zeros_like(pts)
        for i in range(len(pts)):
            neighbors = pts[idxs[i]]
            centered  = neighbors - neighbors.mean(axis=0)
            _, _, Vt  = np.linalg.svd(centered, full_matrices=False)
            normals[i] = Vt[-1]
        return normals

    # ------------------------------------------------------------------
    # Task 1 - Plane RANSAC
    # ------------------------------------------------------------------
    def find_plane_ransac(self, pts, iters=150):
        """
        RANSAC plane fitting.
        Only accepts Y-axis aligned planes (floor/ceiling in OAK-D frame).
        Always returns a valid tuple - never None.
        """
        empty_mask    = np.zeros(len(pts), dtype=bool)
        default_model = (np.array([0., 1., 0.]), 0.0)

        if len(pts) < 3:
            return default_model, empty_mask

        best_mask  = empty_mask.copy()
        best_count = 0
        best_model = default_model

        for _ in range(iters):
            idx = np.random.choice(len(pts), 3, replace=False)
            p0, p1, p2 = pts[idx]
            n = np.cross(p1 - p0, p2 - p0)
            norm = np.linalg.norm(n)
            if norm < 1e-6:
                continue
            n /= norm

            # Only Y-axis aligned planes
            align_y = abs(np.dot(n, np.array([0.0, 1.0, 0.0])))
            if align_y < self.cfg.normal_thresh:
                continue

            d    = -np.dot(n, p0)
            dist = np.abs(pts @ n + d)
            mask  = dist < self.cfg.floor_dist
            count = mask.sum()

            if count > best_count:
                best_count = count
                best_mask  = mask
                best_model = (n, d)

        return best_model, best_mask

    # ------------------------------------------------------------------
    # Safe plane removal helper
    # ------------------------------------------------------------------
    def remove_planes(self, pts, colors, n_planes=3):
        """Remove up to n_planes horizontal planes (floor/ceiling/table)."""
        for _ in range(n_planes):
            if len(pts) < 10:
                break
            _, plane_mask = self.find_plane_ransac(pts)
            if plane_mask.sum() == 0:
                break
            pts    = pts[~plane_mask]
            colors = colors[~plane_mask]
        return pts, colors

    # ------------------------------------------------------------------
    # Task 2 - Euclidean clustering
    # ------------------------------------------------------------------
    def euclidean_cluster(self, pts):
        """
        Region-growing clustering using KDTree radius search.
        Professor fix: sort by size to avoid fitting on noisy small clusters.
        """
        if len(pts) == 0:
            return []
        tree    = cKDTree(pts)
        visited = np.zeros(len(pts), dtype=bool)
        clusters = []

        for seed in range(len(pts)):
            if visited[seed]:
                continue
            queue   = [seed]
            members = []
            visited[seed] = True
            while queue:
                pt_idx = queue.pop()
                members.append(pt_idx)
                neighbors = tree.query_ball_point(
                    pts[pt_idx], self.cfg.cluster_dist)
                for nb in neighbors:
                    if not visited[nb]:
                        visited[nb] = True
                        queue.append(nb)
            if len(members) >= self.cfg.min_cluster_size:
                clusters.append(np.array(members))

        # Sort largest first - best cylinder candidates come first
        clusters.sort(key=lambda c: len(c), reverse=True)

        # Return top candidates only
        return clusters[:self.cfg.max_cylinders * 2]

    # ------------------------------------------------------------------
    # Task 3 - Cylinder RANSAC
    # ------------------------------------------------------------------
    def find_single_cylinder(self, pts, normals, iters=400):
        """
        Fit one cylinder using RANSAC on point-normal pairs.
        Axis = cross product of two normals.
        Inliers = points whose perpendicular distance to axis ≈ radius.
        """
        best_mask  = None
        best_count = 0
        best_model = None
        n_pts = len(pts)
        if n_pts < 10:
            return None, None

        for _ in range(iters):
            i, j = np.random.choice(n_pts, 2, replace=False)
            n1, n2 = normals[i], normals[j]
            axis = np.cross(n1, n2)
            a_norm = np.linalg.norm(axis)
            if a_norm < 0.1:
                continue
            axis /= a_norm

            # Axis must be Y-aligned (vertical cylinder)
            if abs(axis[1]) < self.cfg.cyl_axis_thresh:
                continue

            # Perpendicular distance from each point to axis
            diff = pts - pts[i]
            proj = (diff @ axis).reshape(-1, 1) * axis
            perp = diff - proj
            dist = np.linalg.norm(perp, axis=1)

            # Count inliers within radius tolerance
            r_lo  = self.cfg.cyl_radius - self.cfg.cyl_radius_tol
            r_hi  = self.cfg.cyl_radius + self.cfg.cyl_radius_tol
            mask  = (dist >= r_lo) & (dist <= r_hi)
            count = mask.sum()

            if count > best_count:
                best_count    = count
                best_mask     = mask
                inlier_perp   = perp[mask]
                center_offset = inlier_perp.mean(axis=0)
                center        = pts[i] + center_offset
                radius        = dist[mask].mean()
                best_model    = (center, axis, radius)

        if best_count < self.cfg.min_cyl_inliers:
            return None, None
        return best_model, best_mask

    # ------------------------------------------------------------------
    # Full detection pipeline
    # ------------------------------------------------------------------
    def run(self, pts, colors):
        """
        Full pipeline:
        raw cloud -> box filter -> voxel downsample ->
        plane removal -> normal estimation -> clustering ->
        cylinder RANSAC -> color classification
        """
        # Task 0: preprocessing
        pts, colors = self.box_filter(pts, colors)
        if len(pts) == 0:
            return []
        pts, colors = self.downsample(pts, colors)
        if len(pts) < 20:
            return []

        # Task 1: remove floor/ceiling/table
        pts, colors = self.remove_planes(pts, colors, n_planes=3)
        if len(pts) < 20:
            return []

        # Estimate normals on cleaned cloud
        normals = self.estimate_normals(pts, k=15)

        # Task 2: cluster remaining points
        clusters = self.euclidean_cluster(pts)

        # Task 3 & 4: per cluster cylinder detection + color
        detected = []
        for cluster_idx in clusters:
            c_pts     = pts[cluster_idx]
            c_normals = normals[cluster_idx]
            c_colors  = colors[cluster_idx]

            model, inlier_mask = self.find_single_cylinder(c_pts, c_normals)
            if model is None:
                continue

            # Task 4: average color of inlier points -> HSV -> name
            inlier_colors = c_colors[inlier_mask]
            avg_color     = inlier_colors.mean(axis=0)
            r, g, b       = float(avg_color[0]), float(avg_color[1]), float(avg_color[2])
            name, viz_rgb = self.classify_color(r, g, b)

            detected.append((model, viz_rgb, name))
            if len(detected) >= self.cfg.max_cylinders:
                break

        return detected

    # ------------------------------------------------------------------
    # Clean cloud for stage3 visualization (floor removed)
    # ------------------------------------------------------------------
    def get_clean_cloud(self, pts, colors):
        pts, colors = self.box_filter(pts, colors)
        if len(pts) < 10:
            return pts, colors
        pts, colors = self.downsample(pts, colors)
        if len(pts) < 10:
            return pts, colors
        pts, colors = self.remove_planes(pts, colors, n_planes=3)
        return pts, colors


# ==========================================
# ROS NODE
# ==========================================
class CylinderProcessorNode(Node):
    def __init__(self):
        super().__init__('cylinder_processor_node')
        self.cfg      = PipelineConfig()
        self.pipeline = CylinderPipeline(self.cfg)
        self.pipeline.logger = self.get_logger()

        # Stage publishers for RViz debugging
        self.pub_stage0 = self.create_publisher(
            PointCloud2, 'pipeline/stage0_box',        10)
        self.pub_stage3 = self.create_publisher(
            PointCloud2, 'pipeline/stage3_candidates', 10)

        # Final marker publisher
        marker_pub      = self.create_publisher(MarkerArray, 'viz/detections', 10)
        self.visualizer = CylinderVisualizer(marker_pub)

        self.sub = self.create_subscription(
            PointCloud2, self.cfg.topic, self.listener_callback, 10)

        self.get_logger().info('CylinderProcessorNode ready.')

    # ------------------------------------------------------------------
    def numpy_to_pc2_rgb(self, pts, colors, frame_id):
        """Convert numpy XYZ+RGB arrays to ROS2 PointCloud2 message."""
        msg                 = PointCloud2()
        msg.header.frame_id = frame_id
        msg.height          = 1
        msg.width           = len(pts)
        msg.fields          = [
            PointField(name='x',   offset=0,  datatype=PointField.FLOAT32, count=1),
            PointField(name='y',   offset=4,  datatype=PointField.FLOAT32, count=1),
            PointField(name='z',   offset=8,  datatype=PointField.FLOAT32, count=1),
            PointField(name='rgb', offset=12, datatype=PointField.FLOAT32, count=1),
        ]
        msg.is_bigendian = False
        msg.point_step   = 16
        msg.is_dense     = True
        msg.row_step     = 16 * len(pts)
        c = (np.clip(colors, 0, 1) * 255).astype(np.uint32)
        rgb_packed = (255 << 24) | (c[:, 0] << 16) | (c[:, 1] << 8) | c[:, 2]
        data = np.hstack([
            pts.astype(np.float32),
            rgb_packed.view(np.float32).reshape(-1, 1)
        ])
        msg.data = data.tobytes()
        return msg

    # ------------------------------------------------------------------
    def listener_callback(self, msg):
        """Main callback: raw PointCloud2 -> detected cylinders -> markers."""
        try:
            frame_id = msg.header.frame_id
            stride   = msg.point_step // 4
            raw_data = np.frombuffer(msg.data, dtype=np.float32).reshape(-1, stride)

            # Extract XYZ, remove NaNs
            pts = raw_data[:, :3]
            finite_mask = np.all(np.isfinite(pts), axis=1)
            pts = pts[finite_mask]
            if len(pts) == 0:
                return

            # Decode packed RGB float32
            rgb_uint32 = raw_data[finite_mask, 4].view(np.uint32)
            raw_colors = np.vstack([
                ((rgb_uint32 >> 16) & 0xFF) / 255.0,
                ((rgb_uint32 >>  8) & 0xFF) / 255.0,
                ( rgb_uint32        & 0xFF) / 255.0,
            ]).T

            # Publish stage0: box-filtered cloud
            pts_box, col_box = self.pipeline.box_filter(pts, raw_colors)
            if len(pts_box) > 0:
                self.pub_stage0.publish(
                    self.numpy_to_pc2_rgb(pts_box, col_box, frame_id))

            # Publish stage3: floor-removed clean cloud
            pts_clean, col_clean = self.pipeline.get_clean_cloud(pts, raw_colors)
            if len(pts_clean) > 0:
                self.pub_stage3.publish(
                    self.numpy_to_pc2_rgb(pts_clean, col_clean, frame_id))

            # Run full detection pipeline
            detected_cylinders = self.pipeline.run(pts, raw_colors)

            # Publish cylinder markers
            self.visualizer.publish_viz(detected_cylinders, frame_id)

            if detected_cylinders:
                names = [name for _, _, name in detected_cylinders]
                self.get_logger().info(
                    f'Detected {len(detected_cylinders)} cylinder(s): {names}')

        except Exception as e:
            self.get_logger().error(f'Callback error: {str(e)}')


# ==========================================
# ENTRY POINT
# ==========================================
def main():
    rclpy.init()
    node = CylinderProcessorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()