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

        # Use compressed image topics to reduce transport bandwidth.
        self.rgb_sub_ = message_filters.Subscriber(
            "/camera/color/image_raw/compressed", CompressedImage
        )
        self.depth_sub_ = message_filters.Subscriber(
            "/camera/depth/image_raw/compressedDepth", CompressedImage
        )
        self.odom_sub_ = message_filters.Subscriber("/odom", Odometry)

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


        # Initialize detector synchronizer
        self.sync_detect = message_filters.ApproximateTimeSynchronizer(
            [self.rgb_sub_, self.depth_sub_, self.odom_sub_],
            queue_size=10,
            slop=0.3, # Allow loose sync between odom and camera hardware
        )
        self.sync_detect.registerCallback(self.sync_detect_callback)

        # Initialize value module synchronizer
        self.sync_value = message_filters.ApproximateTimeSynchronizer(
            [self.rgb_sub_, self.depth_sub_, self.odom_sub_],
            queue_size=10,
            slop=0.3,
        )
        self.sync_value.registerCallback(self.sync_value_callback)

        self.processing_detect = False
        self.processing_value = False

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
        self.initial_spin_enabled = rospy.get_param("~initial_spin_enabled", True)
        self.initial_spin_wait = rospy.get_param("~initial_spin_wait", 2.0)
        self.initial_spin_omega = rospy.get_param("~initial_spin_omega", 1.0)
        self.initial_spin_angle = rospy.get_param("~initial_spin_angle", float(2.0 * np.pi))
        self.auto_start_enabled = rospy.get_param("~auto_start_enabled", True)
        self.auto_label = rospy.get_param("~auto_label", "chair")
        self.auto_trigger_timeout = rospy.get_param("~auto_trigger_timeout", 10.0)
        self.auto_trigger_retry_sec = rospy.get_param("~auto_trigger_retry_sec", 0.5)

        # Subscribe to label topic
        rospy.Subscriber("/detector/label", String, self.label_callback, queue_size=1)

        rospy.Timer(rospy.Duration(1.0), self.publish_confidence_threshold)

    def decode_compressed_depth(self, depth_msg):
        """Decode compressed depth (compressedDepth) to a depth cv2 image."""
        np_arr = np.frombuffer(depth_msg.data, np.uint8)
        depth_img = cv2.imdecode(np_arr, cv2.IMREAD_UNCHANGED)
        if depth_img is not None:
            return depth_img

        # compressedDepth may prepend a binary header before PNG bytes.
        png_magic = b"\x89PNG\r\n\x1a\n"
        png_start = depth_msg.data.find(png_magic)
        if png_start < 0:
            raise ValueError("Failed to decode compressed depth image")

        depth_png = np.frombuffer(depth_msg.data[png_start:], np.uint8)
        depth_img = cv2.imdecode(depth_png, cv2.IMREAD_UNCHANGED)
        if depth_img is None:
            raise ValueError("Failed to decode PNG payload in compressedDepth")
        return depth_img

    def sync_detect_callback(self, rgb_msg, depth_msg, odom_msg):
        if self.processing_detect:
            return

        self.processing_detect = True
        try:
            rgb_cv = self.bridge.compressed_imgmsg_to_cv2(
                rgb_msg, desired_encoding="rgb8"
            )
            # Usually Astra depth is 16UC1 (mm) after decode, or 32FC1 (m)
            depth_img = self.decode_compressed_depth(depth_msg)
            
            # 1. 转换为真实的米
            if depth_img.dtype == np.uint16:
                depth_in_meters = depth_img.astype(np.float32) / 1000.0
            else:
                depth_in_meters = depth_img.astype(np.float32)

            # 2. 将真实深度归一化到 [0.0, 1.0]，与 Habitat 数据格式保持一致
            depth_in_meters = np.clip(depth_in_meters, self.depth_min, self.depth_max)
            normalize_depth_img = (depth_in_meters - self.depth_min) / (self.depth_max - self.depth_min)

            depth_cv = np.expand_dims(normalize_depth_img, axis=-1)
            ros_gps, ros_compass = extract_pose_from_odom(odom_msg)
            habitat_gps = ros_pose_to_habitat_gps(ros_gps)
            habitat_compass = np.array([ros_compass[0]], dtype=np.float32)

            # ========== 先发布建图必需数据，避免初始无 label 时白屏 ==========
            mapped_rgb_msg = self.bridge.cv2_to_imgmsg(rgb_cv, encoding="rgb8")
            mapped_rgb_msg.header.frame_id = "base_link"
            mapped_rgb_msg.header.stamp = rgb_msg.header.stamp
            self.habitat_rgb_pub_.publish(mapped_rgb_msg)

            scaled_depth_img = (normalize_depth_img * 65535.0).astype(np.uint16)
            mapped_depth_msg = self.bridge.cv2_to_imgmsg(scaled_depth_img, encoding="16UC1")
            mapped_depth_msg.header.frame_id = "base_link"
            mapped_depth_msg.header.stamp = rgb_msg.header.stamp
            self.habitat_depth_pub_.publish(mapped_depth_msg)

            # Publish /habitat/odom using the same convention as habitat_publisher.py
            copy_compass = deepcopy(habitat_compass[0])
            habitat_odom = Odometry()
            habitat_odom.header.stamp = rgb_msg.header.stamp
            habitat_odom.header.frame_id = "world"
            habitat_odom.child_frame_id = "base_link"
            habitat_odom.pose.pose = Pose(
                position=Point(-habitat_gps[2], -habitat_gps[0], habitat_gps[1]),
                orientation=Quaternion(*tft.quaternion_from_euler(0.0, 0.0, copy_compass)),
            )
            self.habitat_odom_pub_.publish(habitat_odom)

            # Publish /habitat/sensor_pose using habitat_publisher.py convention
            sensor_pose = Odometry()
            sensor_pose.header.stamp = rgb_msg.header.stamp
            sensor_pose.header.frame_id = "world"
            sensor_pose.child_frame_id = "base_link"
            sensor_pose.pose.pose = Pose(
                position=Point(-habitat_gps[2], -habitat_gps[0], habitat_gps[1] + self.camera_height),
                orientation=Quaternion(
                    *tft.quaternion_from_euler(np.pi / 2.0, np.pi, copy_compass + np.pi / 2.0)
                ),
            )
            self.habitat_pose_pub_.publish(sensor_pose)
            # ======================================================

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


        except Exception as e:
            rospy.logerr("detect: Error in synchronized processing: %s", e)
        finally:
            self.processing_detect = False

    def sync_value_callback(self, rgb_msg, depth_msg, odom_msg):
        if self.processing_value:
            return
        self.processing_value = True
        try:
            if self.label is None:
                rospy.logwarn_throttle(5.0, "[value] Waiting for target label on /detector/label")
                return

            rgb_cv = self.bridge.compressed_imgmsg_to_cv2(
                rgb_msg, desired_encoding="rgb8"
            )

            cosine = get_itm_message_cosine(rgb_cv, self.label, self.room)
            rospy.loginfo_throttle(2.0, "value: Computed cosine score: %.3f", cosine)
            
            itm_score_msg = Float64()
            itm_score_msg.data = cosine
            self.itm_score_pub_.publish(itm_score_msg)
        except Exception as e:
            rospy.logerr("value: Error in synchronized processing: %s", e)
        finally:
            self.processing_value = False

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
        confidence_threshold_msg.data = 0.5
        self.confidence_threshold_pub_.publish(confidence_threshold_msg)

    def auto_start(self):
        if not self.auto_start_enabled:
            return

        if self.auto_label:
            self.label_pub_.publish(String(data=self.auto_label))
            rospy.loginfo("[auto-start] Published label: %s", self.auto_label)

        trigger_msg = PoseStamped()
        trigger_msg.header.frame_id = "world"
        trigger_msg.pose.orientation.w = 1.0

        start_t = rospy.Time.now()
        while not rospy.is_shutdown() and (rospy.Time.now() - start_t).to_sec() < self.auto_trigger_timeout:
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

        # Fallback: publish once even if state topic was unavailable
        trigger_msg.header.stamp = rospy.Time.now()
        self.trigger_pub_.publish(trigger_msg)
        rospy.logwarn("[auto-start] Trigger timeout reached, published fallback trigger once")

    def run(self):
        rospy.loginfo("RealWorldNodeLimo running on physical robot...")
        cmd_pub = rospy.Publisher("/cmd_vel", Twist, queue_size=10)

        if self.initial_spin_enabled and self.initial_spin_omega > 1e-6:
            rospy.loginfo(
                "Waiting %.1f seconds for sensors and mapping to initialize...",
                self.initial_spin_wait,
            )
            rospy.sleep(self.initial_spin_wait)

            rospy.loginfo("Executing initial spin for mapping...")
            twist = Twist()
            twist.linear.x = 0.0
            twist.angular.z = self.initial_spin_omega
            spin_duration = abs(self.initial_spin_angle / self.initial_spin_omega)

            start_time = rospy.Time.now()
            rate = rospy.Rate(15)
            while not rospy.is_shutdown() and (rospy.Time.now() - start_time).to_sec() < spin_duration:
                cmd_pub.publish(twist)
                rate.sleep()

            twist.angular.z = 0.0
            cmd_pub.publish(twist)
            rospy.loginfo("Initial spin complete. Now serving as perception bridge...")
        else:
            rospy.loginfo("Initial spin disabled. Serving as perception bridge directly.")

        self.auto_start()
        
        rospy.spin()

@hydra.main(version_base=None, config_path="config", config_name="real_world_test")
def main(cfg: DictConfig):
    node = RealWorldNodeLimo(cfg)
    node.run()

if __name__ == "__main__":
    main()