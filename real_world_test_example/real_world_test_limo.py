#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import sys
import rospy
import numpy as np
import cv2
from cv_bridge import CvBridge
import message_filters
import tf.transformations as tft
from copy import deepcopy
import hydra
from omegaconf import DictConfig

from sensor_msgs.msg import Image, CompressedImage
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Pose, Point, PoseStamped, Quaternion, Twist
from std_msgs.msg import Float64, Int32, String
from plan_env.msg import MultipleMasksWithConfidence

current_dir = os.path.dirname(os.path.realpath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from vlm.utils.get_object_utils import get_object
from vlm.utils.get_itm_message import get_itm_message_cosine
from llm.answer_reader.answer_reader import read_answer
from basic_utils.object_point_cloud_utils.object_point_cloud import (
    get_object_point_cloud,
)

SUPPORTED_TARGET_ALIASES = {
    "chair": "chair",
    "tv": "tv",
    "plant": "potted plant",
    "potted plant": "potted plant",
    "sofa": "couch",
    "couch": "couch",
}
CLI_AUTO_LABEL = None


def normalize_target_label(label):
    normalized = SUPPORTED_TARGET_ALIASES.get(str(label).strip().lower())
    if normalized is None:
        supported = ", ".join(["chair", "tv", "plant", "sofa"])
        raise ValueError(
            f"Unsupported target label '{label}'. Supported targets: {supported}."
        )
    return normalized


def extract_cli_target_label(argv):
    selected_label = None
    cleaned_argv = [argv[0]]
    idx = 1

    while idx < len(argv):
        arg = argv[idx]

        if arg in ("--target", "--label", "-t"):
            if idx + 1 >= len(argv):
                raise ValueError(f"{arg} requires a target label.")
            selected_label = normalize_target_label(argv[idx + 1])
            idx += 2
            continue

        # Keep ROS remapping / Hydra override arguments untouched.
        if ":=" in arg or "=" in arg or arg.startswith("-"):
            cleaned_argv.append(arg)
            idx += 1
            continue

        lowered = arg.strip().lower()
        if lowered in SUPPORTED_TARGET_ALIASES and selected_label is None:
            selected_label = normalize_target_label(arg)
        else:
            cleaned_argv.append(arg)
        idx += 1

    return selected_label, cleaned_argv


def extract_pose_from_odom(odom_msg):
    """
    Extract GPS (position) and compass (yaw) from standard ROS Odometry for Habitat compatibility.
    """
    pos = odom_msg.pose.pose.position
    orn = odom_msg.pose.pose.orientation

    # Limo /odom is usually in ROS standard body frame (x forward, y left, z up).
    # We may need to pass pseudo habitat x, y, z here depending on your map module, 
    # but initially we map directly to standard array.
    gps = np.array([pos.x, pos.y, pos.z], dtype=np.float32)

    # Compass scalar (yaw)
    euler = tft.euler_from_quaternion([orn.x, orn.y, orn.z, orn.w])
    compass_scalar = euler[2]
    compass = np.array([compass_scalar], dtype=np.float32)

    return gps, compass


def ros_pose_to_habitat_gps(ros_gps):
    """Map ROS world position [x, y, z] to Habitat gps convention."""
    return np.array([-ros_gps[1], ros_gps[2], -ros_gps[0]], dtype=np.float32)

class RealWorldNodeLimo:
    def __init__(self, cfg):
        self.config = cfg

        rospy.init_node("real_world_node_limo", anonymous=False)

        self.bridge = CvBridge()

        # Camera topic options: raw or compressed transport
        # Default to compressed transport for real robot deployment.
        self.use_compressed_rgb = rospy.get_param("~use_compressed_rgb", True)
        self.use_compressed_depth = rospy.get_param("~use_compressed_depth", True)

        default_rgb_topic = (
            "/camera/color/image_raw/compressed"
            if self.use_compressed_rgb
            else "/camera/color/image_raw"
        )
        default_depth_topic = (
            "/camera/depth/image_raw/compressedDepth"
            if self.use_compressed_depth
            else "/camera/depth/image_raw"
        )

        self.rgb_topic = rospy.get_param("~rgb_topic", default_rgb_topic)
        self.depth_topic = rospy.get_param("~depth_topic", default_depth_topic)
        self.odom_topic = rospy.get_param("~odom_topic", "/odom")
        self.cmd_vel_topic = rospy.get_param("~cmd_vel_topic", "/cmd_vel")

        rgb_msg_type = CompressedImage if self.use_compressed_rgb else Image
        depth_msg_type = CompressedImage if self.use_compressed_depth else Image

        self.rgb_sub_ = message_filters.Subscriber(self.rgb_topic, rgb_msg_type)
        self.depth_sub_ = message_filters.Subscriber(self.depth_topic, depth_msg_type)
        self.odom_sub_ = message_filters.Subscriber(self.odom_topic, Odometry)

        rospy.loginfo(
            "[topic] rgb=%s (%s), depth=%s (%s), odom=%s",
            self.rgb_topic,
            "compressed" if self.use_compressed_rgb else "raw",
            self.depth_topic,
            "compressedDepth" if self.use_compressed_depth else "raw",
            self.odom_topic,
        )

        # Configure publishers
        self.confidence_threshold_pub_ = rospy.Publisher(
            "/detector/confidence_threshold", Float64, queue_size=10
        )
        self.itm_score_pub_ = rospy.Publisher(
            "/blip2/cosine_score", Float64, queue_size=10
        )
        self.cld_with_score_pub_ = rospy.Publisher(
            "/detector/clouds_with_scores", MultipleMasksWithConfidence, queue_size=10
        )
        self.detect_img_pub_ = rospy.Publisher(
            "/detector/detect_img", Image, queue_size=10
        )
        self.label_pub_ = rospy.Publisher("/detector/label", String, queue_size=1, latch=True)
        self.trigger_pub_ = rospy.Publisher("/move_base_simple/goal", PoseStamped, queue_size=1)
        
        # ========== [新增] 补上给 C++ Planner 喂食的建图话题 ==========
        self.habitat_rgb_pub_ = rospy.Publisher("/habitat/camera_rgb", Image, queue_size=10)
        self.habitat_depth_pub_ = rospy.Publisher("/habitat/camera_depth", Image, queue_size=10)
        self.habitat_odom_pub_ = rospy.Publisher("/habitat/odom", Odometry, queue_size=10)
        self.habitat_pose_pub_ = rospy.Publisher("/habitat/sensor_pose", Odometry, queue_size=10)
        # =========================================================


        # Use a single synchronizer for bridge + detect + value to avoid duplicate sync/decode cost.
        self.sync_all = message_filters.ApproximateTimeSynchronizer(
            [self.rgb_sub_, self.depth_sub_, self.odom_sub_],
            queue_size=10,
            slop=0.3, # Allow loose sync between odom and camera hardware
        )
        self.sync_all.registerCallback(self.sync_callback)

        # Dedicated odom callback for yaw feedback during initial spin and safe auto-start trigger pose.
        self.latest_yaw = None
        self.latest_position = None
        self.latest_orientation = None
        rospy.Subscriber(self.odom_topic, Odometry, self.odom_callback, queue_size=10)

        self.processing_sync = False

        # LLM config 
        llm_cfg = self.config.llm
        self.llm_answer_path = llm_cfg.llm_answer_path
        self.llm_response_path = llm_cfg.llm_response_path
        self.llm_client = llm_cfg.llm_client.llm_client

        self.label = None
        self.llm_answer = []
        self.room = None
        self.fusion_score = 0.0

        # Real-world sensor / startup behavior parameters
        self.camera_height = float(self.config.habitat_sensor.camera_height)
        self.depth_min = float(self.config.habitat_sensor.camera_min_depth)
        self.depth_max = float(self.config.habitat_sensor.camera_max_depth)
        self.depth_range = self.depth_max - self.depth_min
        self._warned_resolution_mismatch = False
        self.initial_spin_enabled = rospy.get_param("~initial_spin_enabled", True)
        self.initial_spin_wait = rospy.get_param("~initial_spin_wait", 2.0)
        self.initial_spin_omega = rospy.get_param("~initial_spin_omega", 1.0)
        self.initial_spin_angle = rospy.get_param("~initial_spin_angle", float(2.0 * np.pi))
        self.initial_spin_rate = float(rospy.get_param("~initial_spin_rate", 20.0))
        self.initial_spin_pub_wait = float(rospy.get_param("~initial_spin_pub_wait", 2.0))
        self.auto_start_enabled = rospy.get_param("~auto_start_enabled", True)
        self.auto_label = rospy.get_param("~auto_label", "chair")
        if CLI_AUTO_LABEL is not None:
            self.auto_label = CLI_AUTO_LABEL
        self.auto_trigger_timeout = float(rospy.get_param("~auto_trigger_timeout", 10.0))
        self.auto_trigger_retry_sec = float(rospy.get_param("~auto_trigger_retry_sec", 0.5))

        # Subscribe to label topic
        rospy.Subscriber("/detector/label", String, self.label_callback, queue_size=1)

        rospy.Timer(rospy.Duration(1.0), self.publish_confidence_threshold)

    def _decode_rgb(self, rgb_msg):
        if self.use_compressed_rgb:
            img = self.bridge.compressed_imgmsg_to_cv2(rgb_msg, desired_encoding="rgb8")
            if img is None:
                np_arr = np.frombuffer(rgb_msg.data, np.uint8)
                bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
                if bgr is not None:
                    img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            return img
        return self.bridge.imgmsg_to_cv2(rgb_msg, desired_encoding="rgb8")

    def _decode_depth(self, depth_msg):
        if self.use_compressed_depth:
            depth = None
            try:
                depth = self.bridge.compressed_imgmsg_to_cv2(
                    depth_msg, desired_encoding="passthrough"
                )
            except Exception:
                depth = None

            if depth is None:
                # Fallback path for compressedDepth transport.
                # Some drivers prepend metadata before the PNG payload.
                data = depth_msg.data
                png_magic = b"\x89PNG\r\n\x1a\n"
                start = data.find(png_magic)
                if start != -1:
                    np_arr = np.frombuffer(data[start:], np.uint8)
                    depth = cv2.imdecode(np_arr, cv2.IMREAD_UNCHANGED)
            return depth
        return self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding="passthrough")

    def sync_callback(self, rgb_msg, depth_msg, odom_msg):
        if self.processing_sync:
            return
        self.processing_sync = True
        try:
            rgb_cv = self._decode_rgb(rgb_msg)
            if rgb_cv is None:
                rospy.logwarn_throttle(5.0, "[detect] Failed to decode RGB image")
                return

            # Usually Astra depth is 16UC1 (mm) or 32FC1 (m)
            depth_img = self._decode_depth(depth_msg)
            if depth_img is None:
                rospy.logwarn_throttle(
                    5.0,
                    "[detect] Failed to decode depth image from topic: %s",
                    self.depth_topic,
                )
                return

            # Keep RGB/depth geometry aligned for object mask to depth projection.
            if rgb_cv.shape[:2] != depth_img.shape[:2]:
                if not self._warned_resolution_mismatch:
                    rospy.logwarn(
                        "[detect] RGB/Depth resolution mismatch: rgb=%s depth=%s. "
                        "Resizing RGB to depth resolution for aligned projection.",
                        str(rgb_cv.shape[:2]),
                        str(depth_img.shape[:2]),
                    )
                    self._warned_resolution_mismatch = True
                depth_h, depth_w = depth_img.shape[:2]
                rgb_cv = cv2.resize(rgb_cv, (depth_w, depth_h), interpolation=cv2.INTER_LINEAR)
            
            # 1. 转换为真实的米
            if depth_img.dtype == np.uint16:
                depth_in_meters = depth_img.astype(np.float32) / 1000.0
            else:
                depth_in_meters = depth_img.astype(np.float32)

            # 2. 将真实深度归一化到 [0.0, 1.0]，与 Habitat 数据格式保持一致
            depth_in_meters = np.clip(depth_in_meters, self.depth_min, self.depth_max)
            depth_range = self.depth_range
            if abs(depth_range) < 1e-6:
                rospy.logwarn_throttle(5.0, "depth range is too small, fallback to 1.0")
                depth_range = 1.0
            normalize_depth_img = (depth_in_meters - self.depth_min) / depth_range

            rgb_stamp = rgb_msg.header.stamp

            depth_cv = np.expand_dims(normalize_depth_img, axis=-1)
            ros_gps, ros_compass = extract_pose_from_odom(odom_msg)
            habitat_gps = ros_pose_to_habitat_gps(ros_gps)
            habitat_compass = np.array([ros_compass[0]], dtype=np.float32)

            # Keep bridge topics flowing even when detector is busy.
            # Order aligned with habitat_publisher.py: depth -> sensor_pose -> rgb -> odom
            scaled_depth_img = (normalize_depth_img * 65535.0).astype(np.uint16)
            mapped_depth_msg = self.bridge.cv2_to_imgmsg(scaled_depth_img, encoding="16UC1")
            mapped_depth_msg.header.frame_id = "base_link"
            mapped_depth_msg.header.stamp = rgb_stamp
            self.habitat_depth_pub_.publish(mapped_depth_msg)

            copy_compass = deepcopy(habitat_compass[0])
            sensor_pose = Odometry()
            sensor_pose.header.stamp = rgb_stamp
            sensor_pose.header.frame_id = "world"
            sensor_pose.child_frame_id = "base_link"
            sensor_pose.pose.pose = Pose(
                position=Point(-habitat_gps[2], -habitat_gps[0], habitat_gps[1] + self.camera_height),
                orientation=Quaternion(
                    *tft.quaternion_from_euler(np.pi / 2.0, np.pi, copy_compass + np.pi / 2.0)
                ),
            )
            self.habitat_pose_pub_.publish(sensor_pose)

            mapped_rgb_msg = self.bridge.cv2_to_imgmsg(rgb_cv, encoding="rgb8")
            mapped_rgb_msg.header.frame_id = "base_link"
            mapped_rgb_msg.header.stamp = rgb_stamp
            self.habitat_rgb_pub_.publish(mapped_rgb_msg)

            habitat_odom = Odometry()
            habitat_odom.header.stamp = rgb_stamp
            habitat_odom.header.frame_id = "world"
            habitat_odom.child_frame_id = "base_link"
            habitat_odom.pose.pose = Pose(
                position=Point(-habitat_gps[2], -habitat_gps[0], habitat_gps[1]),
                orientation=Quaternion(*tft.quaternion_from_euler(0.0, 0.0, copy_compass)),
            )
            self.habitat_odom_pub_.publish(habitat_odom)

            cld_with_score_msg = MultipleMasksWithConfidence()
            cld_with_score_msg.point_clouds = []
            cld_with_score_msg.confidence_scores = []
            cld_with_score_msg.label_indices = []

            if self.label is None:
                rospy.logwarn_throttle(5.0, "[detect] Waiting for target label on /detector/label")
                return

            detect_img, score_list, object_masks_list, label_list = get_object(
                self.label, rgb_cv, self.config.detector, self.llm_answer
            )

            observations = {
                "depth": depth_cv,
                "gps": habitat_gps,
                "compass": habitat_compass,
            }

            obj_point_cloud_list = get_object_point_cloud(
                self.config, observations, object_masks_list
            )
            cld_with_score_msg.point_clouds = obj_point_cloud_list
            cld_with_score_msg.confidence_scores = score_list
            cld_with_score_msg.label_indices = label_list

            self.detect_img_pub_.publish(
                self.bridge.cv2_to_imgmsg(detect_img, encoding="rgb8")
            )

            self.cld_with_score_pub_.publish(cld_with_score_msg)

            # Value branch is computed on the same synchronized frame to avoid duplicate subscriptions.
            cosine = get_itm_message_cosine(rgb_cv, self.label, self.room)
            rospy.loginfo_throttle(2.0, "value: Computed cosine score: %.3f", cosine)

            itm_score_msg = Float64()
            itm_score_msg.data = cosine
            self.itm_score_pub_.publish(itm_score_msg)


        except Exception as e:
            rospy.logerr("detect: Error in synchronized processing: %s", e)
        finally:
            self.processing_sync = False

    def label_callback(self, msg):
        try:
            new_label = str(msg.data)
            if new_label == self.label:
                return
            self.label = new_label
            rospy.loginfo("Received target label: %s", self.label)
            try:
                self.llm_answer, self.room, self.fusion_score = read_answer(
                    self.llm_answer_path, self.llm_response_path, self.label, self.llm_client
                )
            except Exception:
                self.llm_answer = []
                self.room = None
                self.fusion_score = 0.0
        except Exception as e:
            rospy.logerr("label_callback: Error processing label message: %s", e)

    def publish_confidence_threshold(self, event):
        confidence_threshold_msg = Float64()
        threshold = self.fusion_score if self.fusion_score > 0.0 else 0.5
        threshold = float(np.clip(threshold, 0.0, 1.0))
        confidence_threshold_msg.data = threshold
        self.confidence_threshold_pub_.publish(confidence_threshold_msg)

    def odom_callback(self, odom_msg):
        try:
            pos = odom_msg.pose.pose.position
            orn = odom_msg.pose.pose.orientation
            self.latest_position = (float(pos.x), float(pos.y), float(pos.z))
            self.latest_orientation = (
                float(orn.x),
                float(orn.y),
                float(orn.z),
                float(orn.w),
            )
            euler = tft.euler_from_quaternion([orn.x, orn.y, orn.z, orn.w])
            self.latest_yaw = float(euler[2])
        except Exception as e:
            rospy.logwarn_throttle(5.0, "odom_callback parse failed: %s", e)

    @staticmethod
    def _angle_diff(a, b):
        return float(np.arctan2(np.sin(a - b), np.cos(a - b)))

    @staticmethod
    def _publish_stop(cmd_pub, repeat=3, rate_hz=20.0):
        stop_msg = Twist()
        stop_msg.linear.x = 0.0
        stop_msg.angular.z = 0.0
        rate = rospy.Rate(max(rate_hz, 1.0))
        for _ in range(repeat):
            if rospy.is_shutdown():
                break
            cmd_pub.publish(stop_msg)
            rate.sleep()

    def _wait_cmd_vel_subscriber(self, cmd_pub):
        if self.initial_spin_pub_wait <= 1e-3:
            return
        start_t = rospy.Time.now()
        rate = rospy.Rate(10)
        while not rospy.is_shutdown():
            if cmd_pub.get_num_connections() > 0:
                return
            if (rospy.Time.now() - start_t).to_sec() >= self.initial_spin_pub_wait:
                rospy.logwarn(
                    "No subscribers on %s within %.1fs. Still publishing spin command.",
                    self.cmd_vel_topic,
                    self.initial_spin_pub_wait,
                )
                return
            rate.sleep()

    def auto_start(self):
        if not self.auto_start_enabled:
            rospy.loginfo("Auto start disabled. Waiting for external /move_base_simple/goal trigger.")
            return

        trigger_msg = PoseStamped()
        trigger_msg.header.frame_id = "world"
        if self.latest_position is not None:
            trigger_msg.pose.position = Point(*self.latest_position)
        if self.latest_orientation is not None:
            trigger_msg.pose.orientation = Quaternion(*self.latest_orientation)
        else:
            trigger_msg.pose.orientation.w = 1.0

        start_t = rospy.Time.now()
        while not rospy.is_shutdown():
            elapsed = (rospy.Time.now() - start_t).to_sec()
            if elapsed >= self.auto_trigger_timeout:
                break

            state = None
            try:
                state_msg = rospy.wait_for_message("/ros/state", Int32, timeout=0.2)
                state = state_msg.data
            except Exception:
                pass

            # Real FSM::WAIT_TRIGGER = 1
            if state == 1:
                trigger_msg.header.stamp = rospy.Time.now()
                self.trigger_pub_.publish(trigger_msg)
                rospy.loginfo("[auto-start] Published trigger to /move_base_simple/goal")
                return

            if self.auto_trigger_retry_sec > 0.0:
                rospy.sleep(self.auto_trigger_retry_sec)

        trigger_msg.header.stamp = rospy.Time.now()
        self.trigger_pub_.publish(trigger_msg)
        rospy.logwarn("[auto-start] /ros/state unavailable or timeout reached; published fallback trigger once")

    def run(self):
        rospy.loginfo("RealWorldNodeLimo running on physical robot...")
        cmd_pub = rospy.Publisher(self.cmd_vel_topic, Twist, queue_size=10)

        if self.initial_spin_enabled and self.initial_spin_omega > 1e-6:
            rospy.loginfo(
                "Waiting %.1f seconds for sensors and mapping to initialize...",
                self.initial_spin_wait,
            )
            rospy.sleep(self.initial_spin_wait)
            self._wait_cmd_vel_subscriber(cmd_pub)
            self._publish_stop(cmd_pub, repeat=3, rate_hz=self.initial_spin_rate)

            rospy.loginfo("Executing initial spin for mapping...")
            twist = Twist()
            twist.linear.x = 0.0
            target_angle = abs(float(self.initial_spin_angle))
            cmd_omega = abs(float(self.initial_spin_omega))
            twist.angular.z = cmd_omega if self.initial_spin_angle >= 0.0 else -cmd_omega

            # Prefer odom yaw feedback so one full turn is achieved even if base saturates angular speed.
            spin_duration_fallback = target_angle / max(cmd_omega, 1e-3)
            hard_timeout = max(6.0, spin_duration_fallback * 4.0)
            accumulated = 0.0
            last_yaw = self.latest_yaw
            using_odom_feedback = last_yaw is not None

            start_time = rospy.Time.now()
            rate = rospy.Rate(max(self.initial_spin_rate, 1.0))
            while not rospy.is_shutdown():
                cmd_pub.publish(twist)

                elapsed = (rospy.Time.now() - start_time).to_sec()
                if using_odom_feedback:
                    current_yaw = self.latest_yaw
                    if current_yaw is not None:
                        dyaw = abs(self._angle_diff(current_yaw, last_yaw))
                        accumulated += dyaw
                        last_yaw = current_yaw
                    if accumulated >= target_angle:
                        break
                else:
                    if elapsed >= spin_duration_fallback:
                        break

                if elapsed >= hard_timeout:
                    rospy.logwarn(
                        "Initial spin timeout reached (elapsed=%.2fs, accumulated=%.2f rad, target=%.2f rad)",
                        elapsed,
                        accumulated,
                        target_angle,
                    )
                    break
                rate.sleep()

            self._publish_stop(cmd_pub, repeat=5, rate_hz=self.initial_spin_rate)
            rospy.loginfo("Initial spin complete. Now serving as perception bridge...")
        else:
            rospy.loginfo("Initial spin disabled. Serving as perception bridge directly.")

        if self.auto_label:
            self.label_pub_.publish(String(data=self.auto_label))
            rospy.loginfo("[auto-start] Published label after initialization: %s", self.auto_label)

        self.auto_start()
        rospy.spin()

@hydra.main(version_base=None, config_path="config", config_name="real_world_test")
def main(cfg: DictConfig):
    node = RealWorldNodeLimo(cfg)
    node.run()

if __name__ == "__main__":
    try:
        CLI_AUTO_LABEL, sys.argv = extract_cli_target_label(sys.argv)
    except ValueError as exc:
        print(exc)
        sys.exit(2)
    main()