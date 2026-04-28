import sys
import cv2
import torch
import numpy as np
import os
from collections import defaultdict, deque
from datetime import datetime
from PyQt5.QtWidgets import *
from PyQt5.QtCore import *
from PyQt5.QtGui import *
from ultralytics import YOLO
from boxmot import StrongSort

os.environ["CUDA_VISIBLE_DEVICES"] = "0"


# ===================== Perspective Correction Widget =====================
class PerspectiveWidget(QLabel):
    """Widget for setting up perspective correction points"""
    points_set = pyqtSignal(list)

    def __init__(self):
        super().__init__()
        self.setMouseTracking(True)
        self.frame = None
        self.points = []
        self.dragging = False
        self.drag_idx = -1
        self.drawing_enabled = True
        self.setStyleSheet("background:#2d2d44;border:2px solid #00BCD4;border-radius:8px;")

    def set_frame(self, frame):
        self.frame = frame.copy()
        self.update_display()

    def set_drawing_enabled(self, enabled):
        self.drawing_enabled = enabled
        self.update_display()

    def update_display(self):
        if self.frame is None:
            return

        display_frame = self.frame.copy()
        h, w = display_frame.shape[:2]

        # Draw instructions
        if self.drawing_enabled:
            instructions = [
                "PERSPECTIVE CORRECTION SETUP",
                "Set 4 points to define road area:",
                "1. Top-left of road",
                "2. Top-right of road",
                "3. Bottom-right of road",
                "4. Bottom-left of road",
                f"Points set: {len(self.points)}/4",
                "Click to add, drag to adjust"
            ]
            for i, text in enumerate(instructions):
                y_pos = 30 + i * 25
                cv2.putText(display_frame, text, (10, y_pos),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)

        # Draw perspective points and connecting lines
        colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]
        labels = ["TL", "TR", "BR", "BL"]

        for i, point in enumerate(self.points):
            px, py = point
            cv2.circle(display_frame, (px, py), 10, colors[i], -1)
            cv2.circle(display_frame, (px, py), 12, (255, 255, 255), 2)
            cv2.putText(display_frame, labels[i], (px + 15, py - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, colors[i], 2)

        # Draw polygon if all 4 points are set
        if len(self.points) == 4:
            pts = np.array(self.points, np.int32)
            cv2.polylines(display_frame, [pts], True, (0, 255, 255), 2)

            # Draw expected bird's eye view region
            cv2.putText(display_frame, "Perspective area defined!", (10, h - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        pix = QPixmap.fromImage(qimg)
        scaled_pix = pix.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.setPixmap(scaled_pix)

    def get_image_coordinates(self, event):
        pixmap = self.pixmap()
        if pixmap is None or self.frame is None:
            return None, None

        label_size = self.size()
        pixmap_size = pixmap.size()

        if pixmap_size.width() / label_size.width() > pixmap_size.height() / label_size.height():
            scale = pixmap_size.width() / self.frame.shape[1]
        else:
            scale = pixmap_size.height() / self.frame.shape[0]

        x_offset = (label_size.width() - self.frame.shape[1] * scale) / 2
        y_offset = (label_size.height() - self.frame.shape[0] * scale) / 2

        img_x = int((event.x() - x_offset) / scale)
        img_y = int((event.y() - y_offset) / scale)

        return img_x, img_y

    def mousePressEvent(self, event):
        if not self.drawing_enabled or self.frame is None:
            return

        img_x, img_y = self.get_image_coordinates(event)
        if img_x is None or img_y is None:
            return

        # Check if clicking near an existing point for dragging
        for i, point in enumerate(self.points):
            px, py = point
            if abs(img_x - px) < 20 and abs(img_y - py) < 20:
                self.dragging = True
                self.drag_idx = i
                return

        # Add new point
        if len(self.points) < 4:
            self.points.append((img_x, img_y))
            if len(self.points) == 4:
                self.points_set.emit(self.points)
            self.update_display()

    def mouseMoveEvent(self, event):
        if not self.drawing_enabled or self.frame is None:
            return

        if self.dragging and self.drag_idx >= 0:
            img_x, img_y = self.get_image_coordinates(event)
            if img_x is not None and img_y is not None:
                self.points[self.drag_idx] = (img_x, img_y)
                if len(self.points) == 4:
                    self.points_set.emit(self.points)
                self.update_display()

    def mouseReleaseEvent(self, event):
        self.dragging = False
        self.drag_idx = -1

    def reset(self):
        self.points = []
        self.dragging = False
        self.drag_idx = -1
        self.update_display()


# ===================== Line Drawing Widget =====================
class LineDrawWidget(QLabel):
    line_drawn = pyqtSignal(int, int)

    def __init__(self):
        super().__init__()
        self.setMouseTracking(True)
        self.frame = None
        self.line1_y = None
        self.line2_y = None
        self.temp_line_y = None
        self.drawing_enabled = True
        self.analysis_mode = False

    def set_frame(self, frame):
        self.frame = frame.copy()
        self.update_display()

    def set_drawing_enabled(self, enabled):
        self.drawing_enabled = enabled
        if not enabled:
            self.setMouseTracking(False)
            self.temp_line_y = None
        else:
            self.setMouseTracking(True)
        self.update_display()

    def set_analysis_mode(self, enabled, line1_y=None, line2_y=None):
        self.analysis_mode = enabled
        if enabled:
            self.set_drawing_enabled(False)
            self.line1_y = line1_y
            self.line2_y = line2_y
        else:
            self.set_drawing_enabled(True)
            self.line1_y = None
            self.line2_y = None
        self.update_display()

    def update_display(self):
        if self.frame is None:
            return

        display_frame = self.frame.copy()
        h, w = display_frame.shape[:2]

        if self.line1_y is not None:
            cv2.line(display_frame, (0, self.line1_y), (w, self.line1_y), (255, 0, 0), 2)
            if not self.analysis_mode:
                cv2.putText(display_frame, "START LINE", (10, self.line1_y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

        if self.line2_y is not None:
            cv2.line(display_frame, (0, self.line2_y), (w, self.line2_y), (0, 0, 255), 2)
            if not self.analysis_mode:
                cv2.putText(display_frame, "END LINE", (10, self.line2_y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        if self.drawing_enabled and self.temp_line_y is not None:
            cv2.line(display_frame, (0, self.temp_line_y), (w, self.temp_line_y),
                     (0, 255, 255), 2, cv2.LINE_AA)

        if self.analysis_mode:
            status_text = "ANALYSIS MODE - Lines Locked"
            cv2.putText(display_frame, status_text, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        elif self.drawing_enabled:
            if self.line1_y is None:
                instruction = "Click & drag to draw START line"
            elif self.line2_y is None:
                instruction = "Now draw END line"
            else:
                instruction = "Lines set! Configure distance..."
            cv2.putText(display_frame, instruction, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        if self.temp_line_y is not None and self.drawing_enabled:
            cv2.putText(display_frame, f"Y: {self.temp_line_y}", (w - 120, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)

        rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        pix = QPixmap.fromImage(qimg)
        scaled_pix = pix.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.setPixmap(scaled_pix)

    def get_image_coordinates(self, event):
        pixmap = self.pixmap()
        if pixmap is None or self.frame is None:
            return None, None

        label_size = self.size()
        pixmap_size = pixmap.size()

        if pixmap_size.width() / label_size.width() > pixmap_size.height() / label_size.height():
            scale = pixmap_size.width() / self.frame.shape[1]
        else:
            scale = pixmap_size.height() / self.frame.shape[0]

        x_offset = (label_size.width() - self.frame.shape[1] * scale) / 2
        y_offset = (label_size.height() - self.frame.shape[0] * scale) / 2

        img_x = int((event.x() - x_offset) / scale)
        img_y = int((event.y() - y_offset) / scale)

        return img_x, img_y

    def mousePressEvent(self, event):
        if not self.drawing_enabled or self.frame is None or self.analysis_mode:
            return
        _, img_y = self.get_image_coordinates(event)
        if img_y is not None and 0 <= img_y < self.frame.shape[0]:
            self.temp_line_y = img_y
            self.update_display()

    def mouseMoveEvent(self, event):
        if not self.drawing_enabled or self.frame is None or self.analysis_mode:
            return
        _, img_y = self.get_image_coordinates(event)
        if img_y is not None and 0 <= img_y < self.frame.shape[0]:
            self.temp_line_y = img_y
            self.update_display()

    def mouseReleaseEvent(self, event):
        if not self.drawing_enabled or self.frame is None or self.analysis_mode:
            return
        if self.temp_line_y is None:
            return

        if self.line1_y is None:
            self.line1_y = self.temp_line_y
            self.temp_line_y = None
        elif self.line2_y is None:
            self.line2_y = self.temp_line_y
            self.temp_line_y = None

            if self.line1_y > self.line2_y:
                self.line1_y, self.line2_y = self.line2_y, self.line1_y

            self.drawing_enabled = False
            self.line_drawn.emit(self.line1_y, self.line2_y)

        self.update_display()

    def reset_lines(self):
        self.line1_y = None
        self.line2_y = None
        self.temp_line_y = None
        self.drawing_enabled = True
        self.analysis_mode = False
        self.setMouseTracking(True)
        self.update_display()


# ===================== Distance Input Dialog =====================
# ===================== 距离输入对话框 =====================
class DistanceDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("设置标线间的实际距离")
        self.setFixedSize(400, 250)
        self.setStyleSheet("background-color:#2d2d44; color:white;")

        layout = QVBoxLayout()

        title = QLabel("设置测速区间内标线的真实物理距离")
        title.setStyleSheet("font-size:16px; font-weight:bold; margin-bottom:10px;")
        layout.addWidget(title)

        desc = QLabel("距离越短响应越快，距离越长测速越稳定")
        desc.setStyleSheet("font-size:12px; color:#aaa; margin-bottom:10px;")
        layout.addWidget(desc)

        self.distance_input = QDoubleSpinBox()
        self.distance_input.setRange(1.0, 200.0)
        self.distance_input.setValue(10.0)
        self.distance_input.setDecimals(1)
        self.distance_input.setSingleStep(1.0)
        self.distance_input.setSuffix(" 米")
        self.distance_input.setStyleSheet("font-size:18px; padding:8px;")
        layout.addWidget(self.distance_input)

        preset_label = QLabel("快捷预设:")
        preset_label.setStyleSheet("font-size:13px; margin-top:10px;")
        layout.addWidget(preset_label)

        preset_layout = QHBoxLayout()
        presets = [
            ("城市道路", 8), ("干道", 15), ("高速(短)", 25),
            ("高速(中)", 50), ("高速(长)", 100)
        ]

        for name, dist in presets:
            btn = QPushButton(f"{name}\n{dist}m")
            btn.setStyleSheet("background:#4CAF50; padding:8px; font-size:11px; min-height:40px;")
            btn.clicked.connect(lambda checked, d=dist: self.distance_input.setValue(d))
            preset_layout.addWidget(btn)

        layout.addLayout(preset_layout)

        btn_layout = QHBoxLayout()
        ok_btn = QPushButton("确定")
        ok_btn.setStyleSheet("background:#4CAF50; padding:10px 30px; font-size:14px; font-weight:bold;")
        ok_btn.clicked.connect(self.accept)

        cancel_btn = QPushButton("取消")
        cancel_btn.setStyleSheet("background:#f44336; padding:10px 30px; font-size:14px;")
        cancel_btn.clicked.connect(self.reject)

        btn_layout.addWidget(ok_btn)
        btn_layout.addWidget(cancel_btn)
        layout.addLayout(btn_layout)

        self.setLayout(layout)

    def get_distance(self):
        return self.distance_input.value()


# ===================== Video Processing Thread =====================
class VideoThread(QThread):
    frame_signal = pyqtSignal(np.ndarray)
    info_signal = pyqtSignal(dict)
    finished_signal = pyqtSignal()

    def __init__(self, model_path, video_path, output_txt_path, line1_y, line2_y,
                 real_distance, perspective_points=None):
        super().__init__()
        self.model_path = model_path
        self.video_path = video_path
        self.output_txt_path = output_txt_path
        self.is_running = True
        self.is_pause = False
        self.DEVICE = "cuda:0"
        self.CLASSES = [2, 5, 7]

        self.model = YOLO(self.model_path)
        self.model.to(self.DEVICE)

        self.tracker = StrongSort(
            reid_weights="osnet_x0_25_market1501.pt",
            half=False,
            device=self.DEVICE,
            max_age=30
        )

        self.next_id = 1
        self.id_mapping = {}

        self.SPEED_LINE1_Y = line1_y
        self.SPEED_LINE2_Y = line2_y
        self.REAL_DISTANCE_M = real_distance

        # ==================== Perspective Correction ====================
        self.perspective_points = perspective_points
        self.perspective_matrix = None
        self.inverse_matrix = None
        self.use_perspective_correction = False
        self.bev_width = 500
        self.bev_height = 700
        self.frame_height = 720

        if perspective_points and len(perspective_points) == 4:
            self.setup_perspective_correction(perspective_points)

        self.LINE_PIXEL_DISTANCE = abs(self.SPEED_LINE2_Y - self.SPEED_LINE1_Y)
        self.pixel_per_meter = self.LINE_PIXEL_DISTANCE / self.REAL_DISTANCE_M if self.REAL_DISTANCE_M > 0 else 1.0

        self.QUEUE_DETECT_TOP_Y = int(self.SPEED_LINE1_Y * 0.3)
        self.QUEUE_DETECT_BOTTOM_Y = self.SPEED_LINE2_Y
        self.MAX_QUEUE_LENGTH = 60

        # ==================== Direction Analysis ====================
        self.direction_votes = deque(maxlen=200)
        self.primary_direction = None
        self.direction_confidence = 0.0
        self.direction_determined = False
        self.direction_locked = False
        self.direction_check_frames = 30
        self.direction_recheck_interval = 100
        self.direction_check_count = 0
        self.direction_check_results = []
        self.direction_samples_needed = 10

        # ==================== Enhanced Congestion Detection ====================
        self.CONGESTION_FREE_FLOW = 15
        self.CONGESTION_LIGHT = 35
        self.CONGESTION_MODERATE = 55
        self.CONGESTION_HEAVY = 75
        self.CONGESTION_SEVERE = 100

        self.QUEUE_LIGHT_THRESHOLD = 5
        self.QUEUE_MODERATE_THRESHOLD = 10
        self.QUEUE_HEAVY_THRESHOLD = 16
        self.QUEUE_SEVERE_THRESHOLD = 25

        self.SPEED_FREE_FLOW = 50
        self.SPEED_LIGHT = 35
        self.SPEED_MODERATE = 25
        self.SPEED_HEAVY = 15
        self.SPEED_SEVERE = 10

        self.STOPPED_SPEED_THRESHOLD = 5
        self.STOPPED_RATIO_LIGHT = 0.1
        self.STOPPED_RATIO_MODERATE = 0.2
        self.STOPPED_RATIO_HEAVY = 0.4
        self.STOPPED_RATIO_SEVERE = 0.6

        self.congestion_history = deque(maxlen=30)
        self.congestion_stable_counter = 0
        self.congestion_release_counter = 0
        self.CONFIRM_FRAMES = 20
        self.RELEASE_FRAMES = 40
        self.locked_congestion_state = False

        self.congestion_start_time = 0
        self.congestion_duration = 0
        self.peak_queue_length = 0
        self.peak_congestion_score = 0

        self.vehicle_data = defaultdict(lambda: {
            "line1_time": 0,
            "line2_time": 0,
            "counted": False,
            "speed_calculated": False,
            "speed": 0.0,
            "direction": None,
            "movement_direction": None,
            "positions": [],
            "timestamps": [],
            "speeds_history": [],
            "bbox_height": 0,
            "bbox_width": 0,
            "stopped_frames": 0,
            "last_movement_frame": 0,
            "crossed_line1": False,
            "first_seen_above_line1_y": False,
            "first_seen_position": None,
            "initialized_after_line1": False,
            "crossing_started": False,
        })

        self.track_history = defaultdict(lambda: deque(maxlen=15))

        self.total_flow = 0
        self.flow_window = deque(maxlen=60)
        self.flow_per_minute = 0

        self.all_speeds = []
        self.recent_speeds = deque(maxlen=200)
        self.valid_speeds = []
        self.final_speeds = {}

        self.max_speed = 0
        self.min_speed = 999

        self.SPEED_ABSOLUTE_MIN = 3.0
        self.SPEED_ABSOLUTE_MAX = 150.0
        self.TIME_MIN_THRESHOLD = 0.08
        self.TIME_MAX_THRESHOLD = 10.0

        self.speed_ema_alpha = 0.3
        self.global_avg_speed = 0.0

        self.txt_file = None
        try:
            self.txt_file = open(self.output_txt_path, 'w', encoding='utf-8')
            self.txt_file.write("Vehicle_ID,Speed_kmh,Timestamp,Method,Perspective_Corrected\n")
        except Exception as e:
            print(f"Cannot create output file: {e}")

        self.avg_speed = 0.0
        self.median_speed = 0.0
        self.congestion_index = 0.0
        self.smoothed_congestion = 0.0
        self.congestion_level = "Free Flow"
        self.queue_length = 0
        self.stopped_vehicle_count = 0
        self.avg_dissipation_rate = 0.0

        self.queue_history = deque(maxlen=10)
        self.dissipation_history = deque(maxlen=5)
        self.last_flow_time = cv2.getTickCount()

        self.fps = 0
        self.frame_count = 0
        self.start_time = cv2.getTickCount()
        self.road_type = "unknown"

    def setup_perspective_correction(self, points):
        """Setup perspective transformation matrices"""
        try:
            src_points = np.float32(points)
            dst_points = np.float32([
                [0, 0],
                [self.bev_width, 0],
                [self.bev_width, self.bev_height],
                [0, self.bev_height]
            ])

            self.perspective_matrix = cv2.getPerspectiveTransform(src_points, dst_points)
            self.inverse_matrix = cv2.getPerspectiveTransform(dst_points, src_points)
            self.use_perspective_correction = True

            # Recalculate pixel per meter based on bird's eye view
            line1_bev = self.transform_point_y(self.SPEED_LINE1_Y)
            line2_bev = self.transform_point_y(self.SPEED_LINE2_Y)

            if line1_bev and line2_bev:
                bev_pixel_distance = abs(line2_bev - line1_bev)
                if bev_pixel_distance > 0:
                    self.pixel_per_meter = bev_pixel_distance / self.REAL_DISTANCE_M

            print(f"Perspective correction enabled. Pixel/meter: {self.pixel_per_meter:.2f}")

        except Exception as e:
            print(f"Failed to setup perspective correction: {e}")
            self.use_perspective_correction = False

    def transform_point_y(self, y, x=320):
        """Transform y-coordinate to bird's eye view"""
        if not self.use_perspective_correction or self.perspective_matrix is None:
            return y

        try:
            p = np.float32([[x, y]])
            transformed = cv2.perspectiveTransform(p.reshape(-1, 1, 2), self.perspective_matrix)
            return transformed[0][0][1]
        except:
            return y

    def analyze_traffic_direction(self):
        """Analyze primary traffic flow direction with 3-check locking mechanism"""
        if self.direction_locked:
            return

        if not self.direction_votes:
            return

        downward_count = sum(1 for v in self.direction_votes if v == "downward")
        upward_count = sum(1 for v in self.direction_votes if v == "upward")
        total = downward_count + upward_count

        if total < self.direction_samples_needed:
            return

        downward_ratio = downward_count / total
        upward_ratio = upward_count / total

        current_result = None
        current_confidence = 0.0

        if downward_ratio > 0.6:
            current_result = "downward"
            current_confidence = downward_ratio
        elif upward_ratio > 0.6:
            current_result = "upward"
            current_confidence = upward_ratio
        elif total > 30:
            if downward_count >= upward_count:
                current_result = "downward"
                current_confidence = downward_ratio
            else:
                current_result = "upward"
                current_confidence = upward_ratio

        if current_result is None:
            return

        self.direction_check_count += 1
        self.direction_check_results.append(current_result)

        if not self.direction_determined:
            self.primary_direction = current_result
            self.direction_confidence = current_confidence
            self.direction_determined = True

        if self.direction_check_count >= 3:
            results = self.direction_check_results[-3:]
            downward_count = results.count("downward")
            upward_count = results.count("upward")

            if downward_count == 3 or upward_count == 3:
                self.direction_locked = True
                self.primary_direction = results[0]
                self.direction_confidence = 1.0
                print(f"*** Direction LOCKED: {self.primary_direction.upper()} (3/3) ***")
            elif downward_count >= 2:
                self.direction_locked = True
                self.primary_direction = "downward"
                self.direction_confidence = 0.85
                print(f"*** Direction LOCKED: DOWNWARD ({downward_count}/3) ***")
            elif upward_count >= 2:
                self.direction_locked = True
                self.primary_direction = "upward"
                self.direction_confidence = 0.85
                print(f"*** Direction LOCKED: UPWARD ({upward_count}/3) ***")
            else:
                self.primary_direction = current_result
                self.direction_confidence = 0.6
                self.direction_check_results = self.direction_check_results[-1:]
                self.direction_check_count = 1

        self.direction_votes.clear()

    def determine_vehicle_movement(self, track_history):
        """Determine individual vehicle movement direction"""
        if len(track_history) < 5:
            return None

        positions = list(track_history)
        if len(positions) < 3:
            return None

        x_vals = np.arange(len(positions))
        slope, _ = np.polyfit(x_vals, positions, 1)
        total_displacement = positions[-1] - positions[0]

        if slope > 0.8 and total_displacement > 5:
            return "downward"
        elif slope < -0.8 and total_displacement < -5:
            return "upward"
        elif abs(slope) < 0.3:
            return "stationary"
        else:
            if total_displacement > 3:
                return "downward"
            elif total_displacement < -3:
                return "upward"
            else:
                return "stationary"

    def is_valid_traffic_direction(self, vehicle_data):
        """Check if vehicle is moving in primary traffic direction"""
        if not self.direction_determined:
            return True, "direction_undetermined"

        movement = vehicle_data.get("movement_direction")
        if movement is None or movement == "stationary":
            return True, "no_movement"

        if movement == self.primary_direction:
            return True, "primary_direction"
        else:
            return False, "opposite_direction"

    def initialize_vehicle_entry(self, vehicle_data, current_y):
        """Determine vehicle entry point when first detected"""
        if vehicle_data["first_seen_position"] is None:
            vehicle_data["first_seen_position"] = current_y

            if self.direction_determined:
                if self.primary_direction == "downward":
                    if current_y < self.SPEED_LINE1_Y - 10:
                        vehicle_data["first_seen_above_line1_y"] = True
                    else:
                        vehicle_data["first_seen_above_line1_y"] = False
                else:
                    if current_y > self.SPEED_LINE2_Y + 10:
                        vehicle_data["first_seen_above_line1_y"] = True
                    else:
                        vehicle_data["first_seen_above_line1_y"] = False
            else:
                vehicle_data["first_seen_above_line1_y"] = True

    def is_valid_crossing(self, vehicle_data):
        """Validate that vehicle properly crossed measurement zone"""
        if not vehicle_data["first_seen_above_line1_y"]:
            return False, "started_in_measurement_zone"
        if not vehicle_data["crossed_line1"]:
            return False, "not_crossed_start_line"
        if vehicle_data["line1_time"] == 0:
            return False, "no_start_timestamp"
        return True, "valid"

    def detect_line_crossing(self, vehicle_data, current_y, previous_y, current_timestamp):
        """Detect when vehicle crosses speed measurement lines"""
        if self.direction_determined and self.primary_direction == "downward":
            if (previous_y is not None and
                    previous_y < self.SPEED_LINE1_Y <= current_y and
                    not vehicle_data["crossed_line1"]):
                vehicle_data["crossed_line1"] = True
                vehicle_data["line1_time"] = current_timestamp
                vehicle_data["crossing_started"] = True
                return "crossed_line1"

            if (previous_y is not None and
                    previous_y < self.SPEED_LINE2_Y <= current_y and
                    vehicle_data["crossed_line1"] and
                    vehicle_data["line1_time"] > 0 and
                    vehicle_data["crossing_started"] and
                    not vehicle_data["speed_calculated"]):
                vehicle_data["line2_time"] = current_timestamp
                vehicle_data["crossing_started"] = False
                return "crossed_line2"
        else:
            if (previous_y is not None and
                    previous_y > self.SPEED_LINE2_Y >= current_y and
                    not vehicle_data["crossed_line1"]):
                vehicle_data["crossed_line1"] = True
                vehicle_data["line1_time"] = current_timestamp
                vehicle_data["crossing_started"] = True
                return "crossed_line1"

            if (previous_y is not None and
                    previous_y > self.SPEED_LINE1_Y >= current_y and
                    vehicle_data["crossed_line1"] and
                    vehicle_data["line1_time"] > 0 and
                    vehicle_data["crossing_started"] and
                    not vehicle_data["speed_calculated"]):
                vehicle_data["line2_time"] = current_timestamp
                vehicle_data["crossing_started"] = False
                return "crossed_line2"

        return None

    def calculate_pixel_speed_corrected(self, positions, timestamps):
        """Calculate speed using perspective-corrected positions"""
        if len(positions) < 3 or len(timestamps) < 3:
            return None, 0.0

        speeds = []
        confidences = []

        for i in range(len(positions) - 1):
            y1, x1 = positions[i]
            y2, x2 = positions[i + 1]

            if self.use_perspective_correction:
                bev_y1 = self.transform_point_y(y1, x1)
                bev_y2 = self.transform_point_y(y2, x2)
                pixel_dist = abs(bev_y2 - bev_y1)
            else:
                pixel_dist = abs(y2 - y1)

            time_diff = (timestamps[i + 1] - timestamps[i]) / cv2.getTickFrequency()

            if time_diff > 0.01 and pixel_dist > 0:
                real_speed = (pixel_dist / self.pixel_per_meter / time_diff) * 3.6
                confidence = min(1.0, time_diff / 0.5)
                speeds.append(real_speed)
                confidences.append(confidence)

        if not speeds:
            return None, 0.0

        if len(speeds) > 1:
            q1 = np.percentile(speeds, 25)
            q3 = np.percentile(speeds, 75)
            iqr = q3 - q1
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr

            filtered_speeds = []
            filtered_confidences = []
            for s, c in zip(speeds, confidences):
                if lower_bound <= s <= upper_bound:
                    filtered_speeds.append(s)
                    filtered_confidences.append(c)

            if filtered_speeds:
                return np.average(filtered_speeds, weights=filtered_confidences), np.mean(filtered_confidences)

        return speeds[0], confidences[0]

    def validate_speed_measurement(self, speed_kmh, time_diff, vehicle_height_pixels):
        """Comprehensive speed validation"""
        reasons = []
        if speed_kmh < self.SPEED_ABSOLUTE_MIN:
            reasons.append("too_slow")
        if speed_kmh > self.SPEED_ABSOLUTE_MAX:
            reasons.append("too_fast")
        if time_diff < self.TIME_MIN_THRESHOLD:
            reasons.append("crossing_too_fast")
        if time_diff > self.TIME_MAX_THRESHOLD:
            if not self.locked_congestion_state:
                reasons.append("crossing_too_slow")
        if len(self.valid_speeds) >= 20:
            mean_speed = np.mean(self.valid_speeds)
            std_speed = np.std(self.valid_speeds) if len(self.valid_speeds) > 1 else 15
            z_score = abs(speed_kmh - mean_speed) / std_speed if std_speed > 0 else 0
            z_threshold = 3.0 if self.road_type == "highway" else 3.5
            if z_score > z_threshold:
                reasons.append("statistical_outlier")
        return len(reasons) == 0, reasons

    def run(self):
        cap = cv2.VideoCapture(self.video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        ret, test_frame = cap.read()
        if ret:
            self.frame_height = test_frame.shape[0]
            self.QUEUE_DETECT_BOTTOM_Y = self.SPEED_LINE2_Y
            self.QUEUE_DETECT_TOP_Y = int(self.SPEED_LINE1_Y * 0.3)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        while cap.isOpened() and self.is_running:
            if self.is_pause:
                self.msleep(50)
                continue

            ret, frame = cap.read()
            if not ret:
                break

            self.frame_count += 1
            current_timestamp = cv2.getTickCount()

            results = self.model.predict(
                frame, classes=self.CLASSES, conf=0.4,
                verbose=False, device=self.DEVICE
            )

            dets = []
            for r in results:
                if r.boxes is not None:
                    for box in r.boxes:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        conf = box.conf.cpu().numpy()[0]
                        cls = int(box.cls.cpu().numpy()[0])
                        dets.append([x1, y1, x2, y2, conf, cls])

            dets = np.array(dets) if dets else np.empty((0, 6))
            tracks = self.tracker.update(dets, frame)

            current_fixed_ids = []
            current_flow = 0
            self.stopped_vehicle_count = 0

            if self.frame_count % 30 == 0:
                self.update_road_type()
                if self.frame_count >= self.direction_check_frames and not self.direction_locked:
                    self.analyze_traffic_direction()

            for track in tracks:
                original_id = int(track[4])
                if original_id not in self.id_mapping:
                    self.id_mapping[original_id] = self.next_id
                    self.next_id += 1
                fixed_id = self.id_mapping[original_id]
                current_fixed_ids.append(fixed_id)

                x1, y1, x2, y2 = map(int, track[:4])
                center_y = (y1 + y2) / 2
                center_x = (x1 + x2) / 2
                bbox_height = y2 - y1
                bbox_width = x2 - x1

                self.track_history[fixed_id].append(center_y)
                data = self.vehicle_data[fixed_id]
                data["bbox_height"] = bbox_height
                data["bbox_width"] = bbox_width
                data["positions"].append((center_y, center_x))
                data["timestamps"].append(current_timestamp)

                self.initialize_vehicle_entry(data, center_y)

                if len(self.track_history[fixed_id]) >= 5:
                    movement = self.determine_vehicle_movement(self.track_history[fixed_id])
                    if movement:
                        data["movement_direction"] = movement
                        if movement in ["downward", "upward"]:
                            self.direction_votes.append(movement)

                is_valid_dir, dir_reason = self.is_valid_traffic_direction(data)

                if not is_valid_dir and dir_reason == "opposite_direction":
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (100, 100, 100), 1)
                    cv2.putText(frame, "OPPOSITE", (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1)
                    continue
                elif not self.direction_determined:
                    if data.get("movement_direction") in ["downward", "upward"]:
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 1)
                        cv2.putText(frame, "LEARNING...", (x1, y1 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)

                if len(self.track_history[fixed_id]) >= 2:
                    previous_y = list(self.track_history[fixed_id])[-2]
                    crossing_result = self.detect_line_crossing(data, center_y, previous_y, current_timestamp)

                    if crossing_result == "crossed_line2":
                        time_diff = (data["line2_time"] - data["line1_time"]) / cv2.getTickFrequency()

                        if time_diff > 0:
                            is_valid_cross, skip_reason = self.is_valid_crossing(data)

                            if is_valid_cross:
                                speed_kmh_direct = (self.REAL_DISTANCE_M / time_diff) * 3.6

                                pixel_speed, pixel_confidence = self.calculate_pixel_speed_corrected(
                                    data["positions"][-15:], data["timestamps"][-15:]
                                )

                                final_speed = speed_kmh_direct
                                measurement_confidence = 1.0
                                measurement_method = "direct"

                                if pixel_speed is not None and 3 < pixel_speed < 150:
                                    alpha = 0.5
                                    final_speed = alpha * speed_kmh_direct + (1 - alpha) * pixel_speed
                                    measurement_confidence = 0.5 + 0.5 * pixel_confidence
                                    measurement_method = "blended_corrected" if self.use_perspective_correction else "blended"

                                is_valid, reasons = self.validate_speed_measurement(
                                    final_speed, time_diff, bbox_height
                                )

                                if is_valid and self.direction_determined:
                                    if data["speeds_history"]:
                                        prev_speed = np.mean(data["speeds_history"][-3:])
                                        smoothed_speed = (self.speed_ema_alpha * final_speed +
                                                          (1 - self.speed_ema_alpha) * prev_speed)
                                    else:
                                        smoothed_speed = final_speed

                                    data["speeds_history"].append(smoothed_speed)
                                    self.recent_speeds.append(smoothed_speed)
                                    self.valid_speeds.append(smoothed_speed)
                                    self.max_speed = max(self.max_speed, smoothed_speed)
                                    self.min_speed = min(self.min_speed, smoothed_speed)

                                    data["speed"] = smoothed_speed
                                    data["speed_calculated"] = True
                                    self.final_speeds[fixed_id] = smoothed_speed
                                    self.all_speeds.append(smoothed_speed)

                                    if not data["counted"]:
                                        self.total_flow += 1
                                        data["counted"] = True
                                        current_flow += 1
                                        self.last_flow_time = current_timestamp

                                        if self.txt_file:
                                            current_time_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                                            self.txt_file.write(
                                                f"{fixed_id},{smoothed_speed:.1f},{current_time_str},"
                                                f"{measurement_method},{self.use_perspective_correction}\n"
                                            )
                                            self.txt_file.flush()

                if fixed_id in self.final_speeds:
                    if self.final_speeds[fixed_id] < self.STOPPED_SPEED_THRESHOLD:
                        data["stopped_frames"] += 1
                        if data["stopped_frames"] > 10:
                            self.stopped_vehicle_count += 1
                    else:
                        data["stopped_frames"] = 0
                        data["last_movement_frame"] = self.frame_count

                # Display vehicle
                if fixed_id in self.final_speeds:
                    speed = self.final_speeds[fixed_id]
                    if speed > 120:
                        color = (0, 0, 255)
                    elif speed > 100:
                        color = (0, 165, 255)
                    elif speed > 80:
                        color = (0, 255, 255)
                    elif speed > 60:
                        color = (0, 255, 0)
                    elif speed > 30:
                        color = (255, 255, 0)
                    elif speed > self.STOPPED_SPEED_THRESHOLD:
                        color = (0, 140, 255)
                    else:
                        color = (0, 0, 200)

                    display_text = f"ID:{fixed_id} {int(speed)}km/h"
                    if self.use_perspective_correction:
                        display_text += " [C]"
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, display_text, (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                elif data["crossing_started"]:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 2)
                    cv2.putText(frame, f"ID:{fixed_id} [Measuring]", (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
                elif not data["first_seen_above_line1_y"]:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (128, 128, 128), 1)
                    cv2.putText(frame, f"ID:{fixed_id} [INVALID]", (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (128, 128, 128), 1)
                else:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, f"ID:{fixed_id}", (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            self.queue_length = 0
            for fid in current_fixed_ids:
                d = self.vehicle_data[fid]
                if d.get("movement_direction") == "stationary":
                    continue
                if self.direction_determined:
                    if d.get("movement_direction") != self.primary_direction:
                        continue
                if len(self.track_history[fid]) > 0:
                    cy = self.track_history[fid][-1]
                    if self.QUEUE_DETECT_TOP_Y < cy < self.QUEUE_DETECT_BOTTOM_Y:
                        self.queue_length += 1

            self.queue_history.append((current_timestamp, self.queue_length))
            self.flow_window.append(current_flow)

            if len(self.flow_window) >= 60:
                self.flow_per_minute = sum(list(self.flow_window)[-60:])
            elif len(self.flow_window) > 0:
                self.flow_per_minute = sum(self.flow_window) * (60 / len(self.flow_window))
            else:
                self.flow_per_minute = 0

            if self.valid_speeds:
                self.avg_speed = np.mean(self.valid_speeds[-100:])
                self.median_speed = np.median(self.valid_speeds[-100:])
                if self.global_avg_speed == 0:
                    self.global_avg_speed = self.avg_speed
                else:
                    self.global_avg_speed = (0.95 * self.global_avg_speed + 0.05 * self.avg_speed)
            elif self.recent_speeds:
                self.avg_speed = np.mean(self.recent_speeds)
                self.median_speed = np.median(self.recent_speeds)
            else:
                self.avg_speed = 0.0
                self.median_speed = 0.0

            if len(self.queue_history) >= 2:
                dt = (self.queue_history[-1][0] - self.queue_history[-2][0]) / cv2.getTickFrequency()
                if dt > 0:
                    dr = (self.queue_history[-2][1] - self.queue_history[-1][1]) / dt
                    self.dissipation_history.append(dr)
                    self.avg_dissipation_rate = np.mean(self.dissipation_history) if self.dissipation_history else 0.0

            congestion_score, self.congestion_level, _ = self.calculate_congestion_score()
            self.congestion_history.append(congestion_score)
            self.congestion_index = round(congestion_score, 1)

            if congestion_score > self.peak_congestion_score:
                self.peak_congestion_score = congestion_score
            if self.queue_length > self.peak_queue_length:
                self.peak_queue_length = self.queue_length

            if congestion_score >= self.CONGESTION_HEAVY * 0.75:
                if self.congestion_start_time == 0:
                    self.congestion_start_time = current_timestamp
                self.congestion_duration = (current_timestamp - self.congestion_start_time) / cv2.getTickFrequency()
            else:
                self.congestion_start_time = 0
                self.congestion_duration = 0

            for fid in list(self.vehicle_data.keys()):
                if fid not in current_fixed_ids:
                    del self.vehicle_data[fid]
                    self.track_history.pop(fid, None)
                    self.final_speeds.pop(fid, None)

            self.draw_overlay(frame)

            current_time = cv2.getTickCount()
            self.fps = cv2.getTickFrequency() / (current_time - self.start_time)
            self.start_time = current_time

            progress = int((self.frame_count / total_frames) * 100) if total_frames > 0 else 0
            self.frame_signal.emit(frame)
            self.info_signal.emit({
                "total_flow": self.total_flow,
                "avg_speed": round(self.global_avg_speed, 1),
                "median_speed": round(self.median_speed, 1),
                "max_speed": round(self.max_speed, 1),
                "min_speed": round(self.min_speed, 1) if self.min_speed < 999 else 0,
                "congestion": self.congestion_index,
                "congestion_level": self.congestion_level,
                "congestion_duration": round(self.congestion_duration, 1),
                "queue_length": self.queue_length,
                "stopped_vehicles": self.stopped_vehicle_count,
                "flow_per_minute": round(self.flow_per_minute, 1),
                "is_real_congestion": self.congestion_level in ["HEAVY", "SEVERE"],
                "fps": round(self.fps, 1),
                "progress": progress,
                "txt_path": self.output_txt_path,
                "road_type": self.road_type,
                "valid_samples": len(self.valid_speeds),
                "peak_queue": self.peak_queue_length,
                "peak_congestion": round(self.peak_congestion_score, 1),
                "primary_direction": self.primary_direction,
                "direction_confidence": round(self.direction_confidence, 2),
                "direction_determined": self.direction_determined,
                "direction_locked": self.direction_locked,
                "direction_check_count": self.direction_check_count,
                "perspective_corrected": self.use_perspective_correction,
            })

        cap.release()
        if self.txt_file:
            self.write_summary()
            self.txt_file.close()
        self.finished_signal.emit()

    def update_road_type(self):
        if len(self.valid_speeds) < 10:
            return "unknown"
        avg_speed = np.mean(self.valid_speeds)
        p85_speed = np.percentile(self.valid_speeds, 85) if len(self.valid_speeds) > 20 else avg_speed
        if p85_speed > 90:
            self.road_type = "highway"
        elif avg_speed > 50:
            self.road_type = "arterial"
        elif avg_speed > 30:
            self.road_type = "collector"
        else:
            self.road_type = "local"
        return self.road_type

    def calculate_congestion_score(self):
        factors = {}

        if self.queue_length >= self.QUEUE_SEVERE_THRESHOLD:
            queue_score = 100
        elif self.queue_length >= self.QUEUE_HEAVY_THRESHOLD:
            queue_score = 60 + (self.queue_length - self.QUEUE_HEAVY_THRESHOLD) * (
                    25 / (self.QUEUE_SEVERE_THRESHOLD - self.QUEUE_HEAVY_THRESHOLD))
        elif self.queue_length >= self.QUEUE_MODERATE_THRESHOLD:
            queue_score = 35 + (self.queue_length - self.QUEUE_MODERATE_THRESHOLD) * (
                    25 / (self.QUEUE_HEAVY_THRESHOLD - self.QUEUE_MODERATE_THRESHOLD))
        elif self.queue_length >= self.QUEUE_LIGHT_THRESHOLD:
            queue_score = 15 + (self.queue_length - self.QUEUE_LIGHT_THRESHOLD) * (
                    20 / (self.QUEUE_MODERATE_THRESHOLD - self.QUEUE_LIGHT_THRESHOLD))
        else:
            queue_score = (self.queue_length / max(1, self.QUEUE_LIGHT_THRESHOLD)) * 15

        if self.avg_speed <= self.SPEED_SEVERE:
            speed_score = 100
        elif self.avg_speed <= self.SPEED_HEAVY:
            speed_score = 75 + (self.SPEED_HEAVY - self.avg_speed) * (25 / (self.SPEED_HEAVY - self.SPEED_SEVERE))
        elif self.avg_speed <= self.SPEED_MODERATE:
            speed_score = 50 + (self.SPEED_MODERATE - self.avg_speed) * (25 / (self.SPEED_MODERATE - self.SPEED_HEAVY))
        elif self.avg_speed <= self.SPEED_LIGHT:
            speed_score = 25 + (self.SPEED_LIGHT - self.avg_speed) * (25 / (self.SPEED_LIGHT - self.SPEED_MODERATE))
        elif self.avg_speed <= self.SPEED_FREE_FLOW:
            speed_score = (self.SPEED_FREE_FLOW - self.avg_speed) * (25 / (self.SPEED_FREE_FLOW - self.SPEED_LIGHT))
        else:
            speed_score = 0

        total_active = max(1, self.queue_length)
        stopped_ratio = self.stopped_vehicle_count / total_active
        stopped_score = min(100, stopped_ratio * 100)

        if self.road_type == "highway":
            max_flow = 30
        elif self.road_type == "arterial":
            max_flow = 20
        else:
            max_flow = 15
        flow_score = max(0, (1 - self.flow_per_minute / max_flow) * 100)

        total_score = queue_score * 0.40 + speed_score * 0.35 + stopped_score * 0.15 + flow_score * 0.10

        if self.smoothed_congestion == 0:
            self.smoothed_congestion = total_score
        else:
            self.smoothed_congestion = 0.85 * self.smoothed_congestion + 0.15 * total_score

        persistence_bonus = 0
        if self.queue_length >= self.QUEUE_HEAVY_THRESHOLD:
            self.congestion_stable_counter += 1
            if self.congestion_stable_counter > self.CONFIRM_FRAMES:
                persistence_bonus = min(15, (self.congestion_stable_counter - self.CONFIRM_FRAMES) * 0.5)
        else:
            self.congestion_stable_counter = max(0, self.congestion_stable_counter - 2)

        surge_bonus = 10 if self.queue_length >= self.QUEUE_SEVERE_THRESHOLD * 0.8 else 0

        final_score = min(100, max(0, self.smoothed_congestion + persistence_bonus + surge_bonus))

        if final_score >= self.CONGESTION_SEVERE * 0.75:
            level = "SEVERE"
        elif final_score >= self.CONGESTION_HEAVY * 0.75:
            level = "HEAVY"
        elif final_score >= self.CONGESTION_MODERATE * 0.75:
            level = "MODERATE"
        elif final_score >= self.CONGESTION_LIGHT * 0.75:
            level = "LIGHT"
        else:
            level = "FREE_FLOW"

        return final_score, level, factors if 'factors' in locals() else {}

    def draw_overlay(self, frame):
        h, w = frame.shape[:2]

        cv2.rectangle(frame, (0, self.QUEUE_DETECT_TOP_Y),
                      (w, self.QUEUE_DETECT_BOTTOM_Y), (255, 255, 0), 1)

        cv2.line(frame, (0, self.SPEED_LINE1_Y), (w, self.SPEED_LINE1_Y), (255, 0, 0), 2)
        cv2.line(frame, (0, self.SPEED_LINE2_Y), (w, self.SPEED_LINE2_Y), (0, 0, 255), 2)

        cv2.putText(frame, "Start Line", (10, self.SPEED_LINE1_Y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
        cv2.putText(frame, f"End Line ({self.REAL_DISTANCE_M}m)",
                    (10, self.SPEED_LINE2_Y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

        info_panel_top = 5
        info_panel_bottom = info_panel_top + 200
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, info_panel_top), (w, info_panel_bottom), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.3, frame, 0.7, 0)

        y_pos = info_panel_top + 20

        road_colors = {"highway": (0, 255, 0), "arterial": (255, 255, 0),
                       "collector": (0, 255, 255), "local": (255, 0, 255), "unknown": (128, 128, 128)}
        cv2.putText(frame, f"Road: {self.road_type.upper()}", (10, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, road_colors.get(self.road_type, (255, 255, 255)), 1)
        y_pos += 25

        if self.direction_locked:
            direction_text = f"Flow: {self.primary_direction.upper()} [LOCKED]"
            direction_color = (0, 255, 0)
        elif self.direction_determined:
            direction_text = f"Flow: {self.primary_direction.upper()} ({self.direction_confidence:.0%})"
            direction_color = (0, 255, 255)
        else:
            direction_text = f"Flow: LEARNING... ({self.direction_check_count}/3)"
            direction_color = (255, 255, 0)
        cv2.putText(frame, direction_text, (10, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, direction_color, 1)
        y_pos += 25

        congestion_colors = {
            "FREE_FLOW": (0, 255, 0), "LIGHT": (0, 255, 255),
            "MODERATE": (0, 165, 255), "HEAVY": (0, 0, 255), "SEVERE": (0, 0, 128)
        }
        cv2.putText(frame, f"Congestion: {self.congestion_index:.0f}% - {self.congestion_level}",
                    (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    congestion_colors.get(self.congestion_level, (255, 255, 255)), 2)
        y_pos += 25

        cv2.putText(frame, f"Queue: {self.queue_length} (Peak: {self.peak_queue_length})",
                    (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        y_pos += 20

        cv2.putText(frame,
                    f"Speed: Avg {self.global_avg_speed:.0f} | Med {self.median_speed:.0f} | Max {self.max_speed:.0f} km/h",
                    (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        y_pos += 20

        cv2.putText(frame, f"Flow: {self.flow_per_minute:.0f} veh/min | Stopped: {self.stopped_vehicle_count}",
                    (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        y_pos += 20

        if self.use_perspective_correction:
            cv2.putText(frame, "Perspective: CORRECTED", (10, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            y_pos += 20

        if self.congestion_duration > 0:
            cv2.putText(frame, f"Duration: {self.congestion_duration:.0f}s",
                        (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            y_pos += 20

        bottom_y = self.SPEED_LINE2_Y + 25
        cv2.putText(frame, f"Total: {self.total_flow} | Valid: {len(self.valid_speeds)} | FPS: {self.fps:.0f}",
                    (10, bottom_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

    def write_summary(self):
        summary = f"\n\n=== TRAFFIC ANALYSIS SUMMARY ===\n"
        summary += f"Road Type: {self.road_type}\n"
        summary += f"Perspective Correction: {'Yes' if self.use_perspective_correction else 'No'}\n"
        summary += f"Primary Flow Direction: {self.primary_direction}\n"
        summary += f"Direction Confidence: {self.direction_confidence:.1%}\n"
        summary += f"Direction Locked: {self.direction_locked}\n"
        summary += f"Total Vehicles: {self.total_flow}\n"

        if self.valid_speeds:
            summary += f"\nSpeed Statistics:\n"
            summary += f"  Average: {np.mean(self.valid_speeds):.1f} km/h\n"
            summary += f"  Median: {np.median(self.valid_speeds):.1f} km/h\n"
            summary += f"  Max: {self.max_speed:.1f} km/h\n"
            summary += f"  Min: {self.min_speed:.1f} km/h\n"
            summary += f"  Std Dev: {np.std(self.valid_speeds):.1f} km/h\n"

            summary += f"\nSpeed Distribution:\n"
            ranges = [(0, 30), (30, 50), (50, 70), (70, 90), (90, 110), (110, 130), (130, 150)]
            for low, high in ranges:
                count = sum(1 for s in self.valid_speeds if low <= s < high)
                pct = (count / len(self.valid_speeds)) * 100 if self.valid_speeds else 0
                summary += f"  {low:3d}-{high:3d}: {count:3d} ({pct:4.1f}%)\n"

        summary += f"\nCongestion Stats:\n"
        summary += f"  Peak Index: {self.peak_congestion_score:.1f}%\n"
        summary += f"  Peak Queue: {self.peak_queue_length}\n"
        summary += f"  Max Duration: {self.congestion_duration:.0f}s\n"

        self.txt_file.write(summary)

    def pause(self):
        self.is_pause = True

    def resume(self):
        self.is_pause = False

    def stop(self):
        self.is_running = False


# ===================== Main Window =====================
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Traffic Analysis - YOLOv8 + StrongSort + Perspective Correction")
        self.setFixedSize(1400, 1050)
        self.setStyleSheet("background-color:#1e1e2e;color:white;")
        self.VIDEO_W = 1200
        self.VIDEO_H = 680
        self.video_path = ""
        self.model_path = "yolov8s.pt"
        self.output_txt_path = ""
        self.thread = None
        self.line1_y = None
        self.line2_y = None
        self.real_distance = 10.0
        self.cap = None
        self.current_frame = None
        self.lines_drawn = False
        self.analysis_running = False
        self.perspective_points = None
        self.perspective_widget = None
        self.perspective_set = False
        self.setup_mode = False
        self.init_ui()

    def init_ui(self):
        # ===================== 顶部控制栏 =====================
        top_widget = QWidget()
        top_layout = QHBoxLayout()
        btn_style = """
            QPushButton {
                padding: 10px 15px;
                font-size: 13px;
                border-radius: 6px;
                font-weight: bold;
                color: white;
            }
            QPushButton:disabled {
                background-color: #444;
                color: #888;
            }
        """

        self.select_btn = QPushButton("📂 选择视频")
        self.select_btn.setStyleSheet("background:#4CAF50;" + btn_style)
        self.select_btn.clicked.connect(self.select_video)

        self.draw_lines_btn = QPushButton("📏 绘制标线")
        self.draw_lines_btn.setStyleSheet("background:#FF9800;" + btn_style)
        self.draw_lines_btn.clicked.connect(self.start_drawing)
        self.draw_lines_btn.setEnabled(False)

        self.perspective_btn = QPushButton("📐 透视校正")
        self.perspective_btn.setStyleSheet("background:#00BCD4;" + btn_style)
        self.perspective_btn.clicked.connect(self.start_perspective_setup)
        self.perspective_btn.setEnabled(False)

        self.start_btn = QPushButton("▶ 开始分析")
        self.start_btn.setStyleSheet("background:#2196F3;" + btn_style)
        self.start_btn.clicked.connect(self.start_track)
        self.start_btn.setEnabled(False)

        self.pause_btn = QPushButton("⏸ 暂停")
        self.pause_btn.setStyleSheet("background:#FFC107;" + btn_style)
        self.pause_btn.clicked.connect(self.pause_track)

        self.stop_btn = QPushButton("⏹ 停止")
        self.stop_btn.setStyleSheet("background:#f44336;" + btn_style)
        self.stop_btn.clicked.connect(self.stop_track)

        self.open_txt_btn = QPushButton("📊 查看报告")
        self.open_txt_btn.setStyleSheet("background:#9C27B0;" + btn_style)
        self.open_txt_btn.clicked.connect(self.open_txt_file)
        self.open_txt_btn.setEnabled(False)

        # 添加按钮到布局
        for btn in [self.select_btn, self.draw_lines_btn, self.perspective_btn,
                    self.start_btn, self.pause_btn, self.stop_btn, self.open_txt_btn]:
            top_layout.addWidget(btn)
        top_widget.setLayout(top_layout)

        # ===================== 中间视频显示区 =====================
        self.video_label = LineDrawWidget()
        self.video_label.setFixedSize(self.VIDEO_W, self.VIDEO_H)
        self.video_label.setStyleSheet("background:#2d2d44; border:2px solid #555; border-radius:8px;")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.line_drawn.connect(self.on_lines_drawn)

        video_layout = QHBoxLayout()
        video_layout.addStretch()
        video_layout.addWidget(self.video_label)
        video_layout.addStretch()

        # ===================== 底部数据面板 =====================
        info_widget = QWidget()
        info_layout = QGridLayout()
        label_style = "font-size:14px; padding:8px; background:#2d2d44; border-radius:4px; margin:2px;"

        self.road_type_label = QLabel("道路类型: 待识别")
        self.direction_label = QLabel("车流方向: 正在学习...")
        self.congestion_label = QLabel("拥堵指数: 0% - 畅通")
        self.queue_label = QLabel("当前排队: 0 辆 (峰值: 0)")
        self.speed_label = QLabel("平均时速: 0.0 km/h")
        self.median_speed_label = QLabel("中位数速: 0.0 km/h")
        self.stopped_label = QLabel("静止车辆: 0")
        self.flow_label = QLabel("实时流量: 0 辆/分")
        self.duration_label = QLabel("拥堵持续: 0 秒")
        self.fps_label = QLabel("处理帧率: 0 FPS")
        self.status_label = QLabel("系统状态: 等待操作...")
        self.lines_info_label = QLabel("标线状态: 未设置")
        self.perspective_label = QLabel("透视校正: 未配置")
        self.txt_path_label = QLabel("报告路径: 尚未生成")

        # 批量应用样式
        labels = [
            self.road_type_label, self.direction_label, self.congestion_label,
            self.queue_label, self.speed_label, self.median_speed_label,
            self.stopped_label, self.flow_label, self.duration_label,
            self.fps_label, self.status_label, self.lines_info_label,
            self.perspective_label, self.txt_path_label
        ]
        for label in labels:
            label.setStyleSheet(label_style)

        # 网格布局管理 (行, 列)
        info_layout.addWidget(self.road_type_label, 0, 0)
        info_layout.addWidget(self.direction_label, 0, 1)
        info_layout.addWidget(self.congestion_label, 1, 0, 1, 2)  # 跨两列显示
        info_layout.addWidget(self.queue_label, 2, 0)
        info_layout.addWidget(self.speed_label, 2, 1)
        info_layout.addWidget(self.median_speed_label, 3, 0)
        info_layout.addWidget(self.stopped_label, 3, 1)
        info_layout.addWidget(self.flow_label, 4, 0)
        info_layout.addWidget(self.duration_label, 4, 1)
        info_layout.addWidget(self.fps_label, 5, 0)
        info_layout.addWidget(self.status_label, 5, 1)
        info_layout.addWidget(self.lines_info_label, 6, 0)
        info_layout.addWidget(self.perspective_label, 6, 1)
        info_layout.addWidget(self.txt_path_label, 7, 0, 1, 2)
        info_widget.setLayout(info_layout)

        # ===================== 进度条 =====================
        self.progress_bar = QProgressBar()
        self.progress_bar.setStyleSheet("""
            QProgressBar {
                height: 15px; 
                background: #2d2d44; 
                border: 1px solid #555;
                border-radius: 7px; 
                text-align: center;
                color: white;
            }
            QProgressBar::chunk {
                background-color: #2196F3; 
                border-radius: 7px;
            }
        """)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)

        # ===================== 主布局组装 =====================
        main_layout = QVBoxLayout()
        main_layout.setSpacing(10)
        main_layout.setContentsMargins(20, 20, 20, 20)

        main_layout.addWidget(top_widget)
        main_layout.addLayout(video_layout)
        main_layout.addWidget(info_widget)
        main_layout.addWidget(self.progress_bar)

        central_widget = QWidget()
        central_widget.setLayout(main_layout)
        self.setCentralWidget(central_widget)

    def select_video(self):
        """选择并初步加载视频"""
        if self.analysis_running:
            return

        path, _ = QFileDialog.getOpenFileName(
            self, "选择输入视频文件", "", "视频文件 (*.mp4 *.avi *.mov *.mkv)"
        )

        if path:
            self.video_path = path
            # 自动生成报告文件名
            self.output_txt_path = os.path.splitext(path)[0] + "_交通统计报告.txt"

            if self.cap is not None:
                self.cap.release()

            self.cap = cv2.VideoCapture(self.video_path)
            ret, frame = self.cap.read()
            if ret:
                self.current_frame = frame
                self.video_label.reset_lines()  # 重置之前的标线
                self.video_label.set_frame(frame)

                # 更新界面状态
                self.status_label.setText(f"系统状态: 已加载 {os.path.basename(path)}")
                self.txt_path_label.setText(f"报告路径: {os.path.basename(self.output_txt_path)}")

                # 启用后续配置按钮
                self.draw_lines_btn.setEnabled(True)
                self.perspective_btn.setEnabled(True)
                self.start_btn.setEnabled(False)  # 在配置完标线前不能开始
                self.lines_drawn = False
                self.perspective_set = False
                self.line1_y = None
                self.line2_y = None
                self.perspective_points = None
            else:
                QMessageBox.critical(self, "错误", "无法读取视频文件，请检查文件格式是否损坏。")

    def start_drawing(self):
        """进入标线绘制模式"""
        if self.analysis_running or self.current_frame is None:
            return

        self.setup_mode = True
        self.video_label.reset_lines()
        self.video_label.set_drawing_enabled(True)
        self.video_label.set_frame(self.current_frame)
        self.status_label.setText("系统状态: 请在画面上点击并拖拽绘制 [起始线]")
        self.lines_drawn = False
        self.start_btn.setEnabled(False)

    def start_perspective_setup(self):
        """进入透视校正四点设置模式"""
        if self.analysis_running or self.current_frame is None:
            return

        self.setup_mode = True

        reply = QMessageBox.question(self, "透视校正配置",
                                     "是否要设置4个参考点以开启鸟瞰图(BEV)模式？\n\n"
                                     "开启后可大幅提升斜向视角的测速精度。\n"
                                     "点击'是'开始标记，点击'否'跳过。",
                                     QMessageBox.Yes | QMessageBox.No)

        if reply == QMessageBox.No:
            self.perspective_set = False
            self.perspective_label.setText("透视校正: 已跳过")
            if self.lines_drawn: self.start_btn.setEnabled(True)
            return

        # 切换到透视组件
        self.perspective_widget = PerspectiveWidget()
        self.perspective_widget.setFixedSize(self.VIDEO_W, self.VIDEO_H)
        self.perspective_widget.set_frame(self.current_frame)
        self.perspective_widget.points_set.connect(self.on_perspective_set)

        self.video_label.hide()
        # 动态替换 UI 中的组件
        main_layout = self.centralWidget().layout()
        # 这里需要遍历找到 video_label 所在的布局并替换，代码略，同你之前逻辑

        self.status_label.setText("系统状态: 请依次点击道路 1.左上 2.右上 3.右下 4.左下")
        self.perspective_label.setText("透视校正: 正在标记...")

    def on_perspective_set(self, points):
        """透视点设置完成"""
        self.perspective_points = points
        self.perspective_set = True

        # 切回原视频显示组件
        self.perspective_widget.hide()
        self.video_label.show()
        self.video_label.set_frame(self.current_frame)

        self.status_label.setText("系统状态: 透视配置成功")
        self.perspective_label.setText("透视校正: 已配置")

        if self.lines_drawn:
            self.start_btn.setEnabled(True)

    def on_perspective_set(self, points):
        self.perspective_points = points
        self.perspective_set = True

        main_layout = self.centralWidget().layout()
        for i in range(main_layout.count()):
            item = main_layout.itemAt(i)
            if item.layout():
                for j in range(item.layout().count()):
                    sub_item = item.layout().itemAt(j)
                    if sub_item.widget() == self.perspective_widget:
                        item.layout().replaceWidget(self.perspective_widget, self.video_label)
                        break

        self.perspective_widget.hide()
        self.video_label.show()
        self.video_label.set_frame(self.current_frame)

        self.status_label.setText("Status: Perspective correction set")
        self.perspective_label.setText("Perspective: CORRECTED")

        if self.lines_drawn:
            self.start_btn.setEnabled(True)

    def on_lines_drawn(self, line1_y, line2_y):
        """标线绘制完成后的回调"""
        self.line1_y = line1_y
        self.line2_y = line2_y
        self.video_label.set_drawing_enabled(False)

        # 弹出物理距离设置对话框
        dialog = DistanceDialog(self)
        if dialog.exec_() == QDialog.Accepted:
            self.real_distance = dialog.get_distance()
            self.lines_drawn = True
            self.lines_info_label.setText(f"标线状态: 已设置 (间距: {self.real_distance}m)")
            self.status_label.setText("系统状态: 标线设置成功")

            # 如果透视也设置了（或选择跳过），则允许开始
            self.start_btn.setEnabled(True)
        else:
            # 用户取消了对话框
            self.video_label.reset_lines()
            self.line1_y = None
            self.line2_y = None
            self.lines_info_label.setText("标线状态: 已取消设置")
            self.status_label.setText("系统状态: 已取消标线设置")

        self.setup_mode = False

    def start_track(self):
        """开始执行 YOLO + StrongSort 分析"""
        if self.analysis_running: return

        if not os.path.exists(self.model_path):
            QMessageBox.warning(self, "缺少权重文件",
                                f"找不到模型文件: {self.model_path}\n请确保 .pt 文件在程序目录下。")
            return

        # 界面状态锁定
        self.analysis_running = True
        self.select_btn.setEnabled(False)
        self.draw_lines_btn.setEnabled(False)
        self.perspective_btn.setEnabled(False)
        self.start_btn.setEnabled(False)

        # 设置绘图组件进入分析模式
        self.video_label.set_analysis_mode(True, self.line1_y, self.line2_y)

        # 开启线程
        self.thread = VideoThread(
            self.model_path, self.video_path, self.output_txt_path,
            self.line1_y, self.line2_y, self.real_distance,
            self.perspective_points if self.perspective_set else None
        )
        self.thread.frame_signal.connect(self.update_frame)
        self.thread.info_signal.connect(self.update_info)
        self.thread.finished_signal.connect(self.track_finished)
        self.thread.start()

        self.status_label.setText("系统状态: 正在分析中...")
        self.open_txt_btn.setEnabled(True)

    def pause_track(self):
        if not self.thread or not self.analysis_running:
            return
        if self.thread.is_pause:
            self.thread.resume()
            self.pause_btn.setText("Pause")
        else:
            self.thread.pause()
            self.pause_btn.setText("Resume")

    def stop_track(self):
        if self.thread:
            self.thread.stop()
            self.thread.wait()
            self.thread = None
        self.analysis_running = False
        self.progress_bar.setValue(0)
        self.pause_btn.setText("Pause")
        self.select_btn.setEnabled(True)
        self.draw_lines_btn.setEnabled(True)
        self.perspective_btn.setEnabled(True)
        self.start_btn.setEnabled(True)
        self.video_label.set_analysis_mode(False)
        if self.current_frame is not None and self.line1_y is not None and self.line2_y is not None:
            self.video_label.set_frame(self.current_frame)
            self.video_label.line1_y = self.line1_y
            self.video_label.line2_y = self.line2_y
            self.video_label.update_display()

    def open_txt_file(self):
        """打开生成的统计报告"""
        if self.output_txt_path and os.path.exists(self.output_txt_path):
            try:
                os.startfile(self.output_txt_path)
            except Exception as e:
                QMessageBox.warning(self, "无法打开", f"打开文件失败: {e}")
        else:
            QMessageBox.warning(self, "未发现报告", "统计报告文件尚未生成或已被移动。")

    def update_frame(self, frame):
        if not self.analysis_running:
            return
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        pix = QPixmap.fromImage(qimg).scaled(self.VIDEO_W, self.VIDEO_H,
                                             Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.video_label.setPixmap(pix)

    def update_info(self, info):
        """
        接收并更新来自 VideoThread 的实时统计信息
        :param info: 包含所有统计数据的字典
        """
        # 如果分析已停止，不再更新界面，防止数据残留
        if not self.analysis_running:
            return

        # 1. 道路类型转换
        road_names = {
            "highway": "高速公路",
            "arterial": "城市干道",
            "collector": "支路",
            "local": "本地道路",
            "unknown": "正在识别..."
        }
        self.road_type_label.setText(f"道路类型: {road_names.get(info.get('road_type', 'unknown'), '...')}")

        # 2. 车流方向逻辑 (显示学习进度或锁定状态)
        direction_locked = info.get('direction_locked', False)
        direction_determined = info.get('direction_determined', False)
        check_count = info.get('direction_check_count', 0)
        primary_dir = info.get('primary_direction', 'unknown')

        # 将英文方向转为中文描述
        dir_map = {"downward": "向下(远离)", "upward": "向上(靠近)", "unknown": "未知"}
        chinese_dir = dir_map.get(primary_dir, "未知")

        if direction_locked:
            self.direction_label.setText(f"车流方向: {chinese_dir} [已锁定]")
            self.direction_label.setStyleSheet(
                "font-size:14px; padding:6px; background:#2d2d44; color:#00FF00; font-weight:bold;")
        elif direction_determined:
            confidence = info.get('direction_confidence', 0)
            self.direction_label.setText(f"车流方向: {chinese_dir} ({confidence:.0%})")
            self.direction_label.setStyleSheet("font-size:14px; padding:6px; background:#2d2d44; color:#FFFF00;")
        else:
            self.direction_label.setText(f"车流方向: 学习中... ({check_count}/3)")
            self.direction_label.setStyleSheet("font-size:14px; padding:6px; background:#2d2d44; color:#FFA500;")

        # 3. 拥堵等级与动态配色
        congestion = info['congestion']
        con_level = info.get('congestion_level', 'FREE_FLOW')

        # 定义中文等级和对应的颜色代码
        con_map = {
            "FREE_FLOW": ("畅通", "#00FF00"),  # 绿色
            "LIGHT": ("轻微拥堵", "#FFD700"),  # 金黄色
            "MODERATE": ("中度拥堵", "#FFA500"),  # 橙色
            "HEAVY": ("重度拥堵", "#FF4500"),  # 橙红色
            "SEVERE": ("严重拥堵", "#8B0000")  # 深红色
        }
        level_text, color_hex = con_map.get(con_level, ("未知", "#FFFFFF"))

        self.congestion_label.setText(f"拥堵指数: {congestion}% - {level_text}")
        self.congestion_label.setStyleSheet(
            f"font-size:16px; padding:6px; background:#2d2d44; border-radius:4px; margin:2px; color:{color_hex}; font-weight:bold;"
        )

        # 4. 实时统计数据更新
        self.queue_label.setText(f"当前排队: {info['queue_length']} 辆 (峰值: {info.get('peak_queue', 0)})")
        self.speed_label.setText(f"平均时速: {info['avg_speed']:.1f} km/h")
        self.median_speed_label.setText(f"中位数速: {info.get('median_speed', 0):.1f} km/h")

        # 停止车辆统计与比例
        stopped = info.get('stopped_vehicles', 0)
        self.stopped_label.setText(f"静止车辆: {stopped} 辆")

        # 流量与耗时
        self.flow_label.setText(f"实时流量: {info.get('flow_per_minute', 0):.1f} 辆/分")
        self.duration_label.setText(f"拥堵持续: {info.get('congestion_duration', 0):.1f} 秒")
        self.fps_label.setText(f"处理帧率: {info['fps']:.1f} FPS")

        # 5. 系统底层状态
        # 报告路径只保留文件名，避免路径太长撑破界面
        full_path = info.get('txt_path', '')
        file_name = full_path.split('/')[-1] if '/' in full_path else full_path.split('\\')[-1]
        self.txt_path_label.setText(f"报告文件: {file_name}")

        # 透视校正状态提醒
        if info.get('perspective_corrected', False):
            self.perspective_label.setText("透视校正: 已开启 (BEV模式)")
            self.perspective_label.setStyleSheet("font-size:14px; padding:6px; background:#2d2d44; color:#00FF00;")
        else:
            self.perspective_label.setText("透视校正: 未开启 (标准视角)")
            self.perspective_label.setStyleSheet("font-size:14px; padding:6px; background:#2d2d44; color:#FFA500;")

        # 6. 进度条更新
        self.progress_bar.setValue(info['progress'])

    def track_finished(self):
        """线程结束后的界面恢复"""
        self.analysis_running = False
        self.select_btn.setEnabled(True)
        self.draw_lines_btn.setEnabled(True)
        self.perspective_btn.setEnabled(True)
        self.start_btn.setEnabled(True)
        self.video_label.set_analysis_mode(False)

        QMessageBox.information(self, "分析完成",
                                f"所有帧处理完毕！\n\n详细报告已生成至：\n{self.output_txt_path}")
        self.status_label.setText("系统状态: 分析已完1成")
        self.thread = None

    def closeEvent(self, event):
        if self.cap is not None:
            self.cap.release()
        if self.thread and self.thread.isRunning():
            self.thread.stop()
            self.thread.wait()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())