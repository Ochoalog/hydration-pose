import argparse
import csv
import ctypes
import math
import time
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path

import cv2
import mediapipe as mp
from ultralytics import YOLO as ObjectYOLO


CSV_FIELDS = [
    "timestamp",
    "frame",
    "model",
    "class",
    "confidence",
    "mouth_bottle_distance",
    "left_hand_bottle_distance",
    "right_hand_bottle_distance",
    "hydration_state",
    "drink_detected",
    "inference_ms",
    "fps",
]

COCO_HYDRATION_CLASS_IDS = {39, 41}
DEFAULT_CLASS_NAMES = {"bottle", "cup", "garrafa", "copo", "squeeze"}


class HydrationState(str, Enum):
    MONITORING = "Monitoring"
    APPROACHING = "Bottle Approaching Face"
    DRINKING = "Drinking"
    REGISTERED = "Drink Event Registered"


@dataclass
class Detection:
    class_name: str
    confidence: float
    center: tuple[float, float]
    box: tuple[int, int, int, int]


@dataclass
class PosePoints:
    nose: tuple[float, float] | None
    mouth_center: tuple[float, float] | None
    left_wrist: tuple[float, float] | None
    right_wrist: tuple[float, float] | None
    left_elbow: tuple[float, float] | None
    right_elbow: tuple[float, float] | None


class MediaPipePoseTracker:
    def __init__(self, model_complexity: int = 1, min_detection_confidence: float = 0.5, min_tracking_confidence: float = 0.5):
        self.backend = "tasks"
        self.holistic = None
        self.landmarker = None
        self.timestamp_ms = 0
        self.model_path = Path("models/pose_landmarker_heavy.task")

        if hasattr(mp, "solutions") and hasattr(mp.solutions, "holistic"):
            self.backend = "holistic"
            self.mp_holistic = mp.solutions.holistic
            self.landmark = self.mp_holistic.PoseLandmark
            self.holistic = self.mp_holistic.Holistic(
                static_image_mode=False,
                model_complexity=model_complexity,
                smooth_landmarks=True,
                enable_segmentation=False,
                refine_face_landmarks=True,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
        else:
            self._init_tasks_pose(min_detection_confidence, min_tracking_confidence)

    def _init_tasks_pose(self, min_detection_confidence: float, min_tracking_confidence: float):
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"MediaPipe Tasks model not found: {self.model_path}. "
                "Keep pose_landmarker_heavy.task in the models directory or change MediaPipePoseTracker.model_path."
            )
        from mediapipe.tasks import python as mp_tasks
        from mediapipe.tasks.python import vision as mp_vision

        base_options = mp_tasks.BaseOptions(model_asset_path=str(self.model_path))
        options = mp_vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=min_detection_confidence,
            min_pose_presence_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self.landmarker = mp_vision.PoseLandmarker.create_from_options(options)

    def process(self, frame) -> PosePoints:
        if self.backend == "holistic":
            return self._process_holistic(frame)
        return self._process_tasks_pose(frame)

    def _process_holistic(self, frame) -> PosePoints:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        result = self.holistic.process(rgb)
        height, width = frame.shape[:2]

        def pose_point(index):
            if not result.pose_landmarks:
                return None
            lm = result.pose_landmarks.landmark[index]
            if lm.visibility < 0.35:
                return None
            return float(lm.x * width), float(lm.y * height)

        mouth_center = None
        if result.face_landmarks:
            upper = result.face_landmarks.landmark[13]
            lower = result.face_landmarks.landmark[14]
            mouth_center = (
                float((upper.x + lower.x) * 0.5 * width),
                float((upper.y + lower.y) * 0.5 * height),
            )
        else:
            left_mouth = pose_point(self.landmark.MOUTH_LEFT.value)
            right_mouth = pose_point(self.landmark.MOUTH_RIGHT.value)
            if left_mouth and right_mouth:
                mouth_center = (
                    (left_mouth[0] + right_mouth[0]) * 0.5,
                    (left_mouth[1] + right_mouth[1]) * 0.5,
                )

        return PosePoints(
            nose=pose_point(self.landmark.NOSE.value),
            mouth_center=mouth_center,
            left_wrist=pose_point(self.landmark.LEFT_WRIST.value),
            right_wrist=pose_point(self.landmark.RIGHT_WRIST.value),
            left_elbow=pose_point(self.landmark.LEFT_ELBOW.value),
            right_elbow=pose_point(self.landmark.RIGHT_ELBOW.value),
        )

    def _process_tasks_pose(self, frame) -> PosePoints:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        self.timestamp_ms += 33
        result = self.landmarker.detect_for_video(mp_image, self.timestamp_ms)
        height, width = frame.shape[:2]

        def pose_point(index):
            if not result.pose_landmarks:
                return None
            landmarks = result.pose_landmarks[0]
            if len(landmarks) <= index:
                return None
            lm = landmarks[index]
            visibility = getattr(lm, "visibility", 1.0)
            if visibility < 0.35:
                return None
            return float(lm.x * width), float(lm.y * height)

        left_mouth = pose_point(9)
        right_mouth = pose_point(10)
        mouth_center = None
        if left_mouth and right_mouth:
            mouth_center = (
                (left_mouth[0] + right_mouth[0]) * 0.5,
                (left_mouth[1] + right_mouth[1]) * 0.5,
            )

        return PosePoints(
            nose=pose_point(0),
            mouth_center=mouth_center,
            left_wrist=pose_point(15),
            right_wrist=pose_point(16),
            left_elbow=pose_point(13),
            right_elbow=pose_point(14),
        )

    def close(self):
        if self.holistic:
            self.holistic.close()
        if self.landmarker:
            self.landmarker.close()


class HydrationStateMachine:
    def __init__(self, drink_frames: int, approach_frames: int, cooldown_seconds: float):
        self.drink_frames = drink_frames
        self.approach_frames = approach_frames
        self.cooldown_seconds = cooldown_seconds
        self.near_mouth_frames = 0
        self.last_drink_time = 0.0
        self.total_events = 0
        self.event_times: list[float] = []
        self.state = HydrationState.MONITORING

    def update(self, bottle_near_mouth: bool, hand_holding_bottle: bool) -> tuple[HydrationState, bool]:
        candidate = bottle_near_mouth and hand_holding_bottle
        if candidate:
            self.near_mouth_frames += 1
        else:
            self.near_mouth_frames = 0
            self.state = HydrationState.MONITORING
            return self.state, False

        now = time.time()
        if self.near_mouth_frames < self.approach_frames:
            self.state = HydrationState.APPROACHING
            return self.state, False

        if self.near_mouth_frames < self.drink_frames:
            self.state = HydrationState.DRINKING
            return self.state, False

        if now - self.last_drink_time < self.cooldown_seconds:
            self.state = HydrationState.DRINKING
            return self.state, False

        self.last_drink_time = now
        self.event_times.append(now)
        self.total_events += 1
        self.near_mouth_frames = 0
        self.state = HydrationState.REGISTERED
        return self.state, True


class CsvLogger:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open("w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.file, fieldnames=CSV_FIELDS)
        self.writer.writeheader()

    def write(self, row: dict):
        self.writer.writerow(row)
        self.file.flush()

    def close(self):
        self.file.close()


def parse_source(value: str):
    return int(value) if value.isdigit() else value


def euclidean(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def format_metric(value):
    return "" if value is None else f"{value:.2f}"


def get_screen_size() -> tuple[int, int]:
    try:
        user32 = ctypes.windll.user32
        user32.SetProcessDPIAware()
        return int(user32.GetSystemMetrics(0)), int(user32.GetSystemMetrics(1))
    except Exception:
        return 1280, 720


def resize_display_window(window_name: str, frame_shape, screen_ratio: float = 0.70):
    screen_width, screen_height = get_screen_size()
    max_width = int(screen_width * screen_ratio)
    max_height = int(screen_height * screen_ratio)
    frame_height, frame_width = frame_shape[:2]
    scale = min(max_width / frame_width, max_height / frame_height)
    window_width = max(320, int(frame_width * scale))
    window_height = max(240, int(frame_height * scale))
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, window_width, window_height)


def best_hydration_object(result, allowed_names: set[str]) -> Detection | None:
    if result.boxes is None or len(result.boxes) == 0:
        return None

    names = result.names
    best = None
    for box in result.boxes:
        class_id = int(box.cls.item())
        class_name = str(names.get(class_id, class_id)).lower()
        is_coco_target = class_id in COCO_HYDRATION_CLASS_IDS
        is_named_target = class_name in allowed_names
        if not is_coco_target and not is_named_target:
            continue

        confidence = float(box.conf.item())
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
        detection = Detection(
            class_name=class_name,
            confidence=confidence,
            center=((float(x1) + float(x2)) / 2.0, (float(y1) + float(y2)) / 2.0),
            box=(int(x1), int(y1), int(x2), int(y2)),
        )
        if best is None or detection.confidence > best.confidence:
            best = detection
    return best


def compute_distances(pose: PosePoints, detection: Detection | None) -> tuple[float | None, float | None, float | None]:
    if detection is None:
        return None, None, None
    mouth_distance = euclidean(pose.mouth_center, detection.center) if pose.mouth_center else None
    left_distance = euclidean(pose.left_wrist, detection.center) if pose.left_wrist else None
    right_distance = euclidean(pose.right_wrist, detection.center) if pose.right_wrist else None
    return mouth_distance, left_distance, right_distance


def hydration_conditions(
    mouth_bottle_distance,
    left_hand_bottle_distance,
    right_hand_bottle_distance,
    frame_shape,
) -> tuple[bool, bool]:
    height, width = frame_shape[:2]
    scale = math.hypot(width, height)
    mouth_threshold = scale * 0.18
    hand_threshold = scale * 0.16
    bottle_near_mouth = mouth_bottle_distance is not None and mouth_bottle_distance <= mouth_threshold
    hand_distances = [d for d in [left_hand_bottle_distance, right_hand_bottle_distance] if d is not None]
    hand_holding_bottle = any(distance <= hand_threshold for distance in hand_distances)
    return bottle_near_mouth, hand_holding_bottle


def draw_line(frame, start, end, color):
    if start is not None and end is not None:
        cv2.line(frame, (int(start[0]), int(start[1])), (int(end[0]), int(end[1])), color, 1, cv2.LINE_AA)


def draw_point(frame, point, color, label):
    if point is None:
        return
    x, y = int(point[0]), int(point[1])
    cv2.circle(frame, (x, y), 5, color, -1, cv2.LINE_AA)
    cv2.putText(frame, label, (x + 7, y - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)


def draw_overlay(
    frame,
    model_label,
    detection,
    pose,
    mouth_distance,
    left_distance,
    right_distance,
    hydration_state,
    drink_detected,
    fps,
):
    object_center = detection.center if detection else None
    confidence = detection.confidence if detection else None

    if detection:
        x1, y1, x2, y2 = detection.box
        color = (60, 230, 80) if drink_detected else (50, 170, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.circle(frame, (int(detection.center[0]), int(detection.center[1])), 4, color, -1, cv2.LINE_AA)
        cv2.putText(
            frame,
            f"{detection.class_name} {detection.confidence:.2f}",
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

    draw_point(frame, pose.mouth_center, (0, 255, 255), "mouth")
    draw_point(frame, pose.nose, (255, 220, 80), "nose")
    draw_point(frame, pose.left_wrist, (255, 120, 120), "L wrist")
    draw_point(frame, pose.right_wrist, (120, 180, 255), "R wrist")
    draw_point(frame, pose.left_elbow, (190, 100, 140), "L elbow")
    draw_point(frame, pose.right_elbow, (100, 130, 190), "R elbow")

    draw_line(frame, pose.mouth_center, object_center, (0, 255, 255))
    draw_line(frame, pose.left_wrist, object_center, (255, 120, 120))
    draw_line(frame, pose.right_wrist, object_center, (120, 180, 255))

    panel_width = 250
    cv2.rectangle(frame, (8, 8), (panel_width, 132), (15, 15, 15), -1)
    lines = [
        f"Model: {model_label}",
        f"Confidence: {format_metric(confidence)}",
        f"Mouth -> Bottle: {format_metric(mouth_distance)} px",
        f"Status: {hydration_state.value}",
    ]
    for index, line in enumerate(lines):
        color = (60, 230, 80) if hydration_state in {HydrationState.DRINKING, HydrationState.REGISTERED} else (240, 240, 240)
        cv2.putText(frame, line, (18, 32 + index * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 1, cv2.LINE_AA)


def run_detector(
    *,
    model_label: str,
    object_model_path: str,
    log_path: str,
    source,
    conf: float,
    iou: float,
    show: bool,
    save_video: str | None,
    drink_frames: int,
    approach_frames: int,
    cooldown_seconds: float,
    allowed_classes: set[str],
):
    pose_tracker = MediaPipePoseTracker()
    object_model = ObjectYOLO(object_model_path)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        pose_tracker.close()
        raise RuntimeError(f"Could not open video source: {source}")

    logger = CsvLogger(Path(log_path))
    state_machine = HydrationStateMachine(
        drink_frames=drink_frames,
        approach_frames=approach_frames,
        cooldown_seconds=cooldown_seconds,
    )
    writer = None
    frame_id = 0
    window_name = f"Hydration Detector - {model_label}"
    window_configured = False

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_id += 1
            start = time.perf_counter()

            pose = pose_tracker.process(frame)
            object_results = object_model(frame, verbose=False, conf=conf, iou=iou)

            inference_ms = (time.perf_counter() - start) * 1000.0
            fps = 1000.0 / inference_ms if inference_ms > 0 else 0.0

            detection = best_hydration_object(object_results[0], allowed_classes)
            mouth_distance, left_distance, right_distance = compute_distances(pose, detection)
            bottle_near_mouth, hand_holding_bottle = hydration_conditions(
                mouth_distance,
                left_distance,
                right_distance,
                frame.shape,
            )
            hydration_state, drink_detected = state_machine.update(bottle_near_mouth, hand_holding_bottle)

            logger.write(
                {
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "frame": frame_id,
                    "model": model_label,
                    "class": detection.class_name if detection else "",
                    "confidence": format_metric(detection.confidence if detection else None),
                    "mouth_bottle_distance": format_metric(mouth_distance),
                    "left_hand_bottle_distance": format_metric(left_distance),
                    "right_hand_bottle_distance": format_metric(right_distance),
                    "hydration_state": hydration_state.value,
                    "drink_detected": str(drink_detected),
                    "inference_ms": f"{inference_ms:.2f}",
                    "fps": f"{fps:.2f}",
                }
            )

            if show or save_video:
                draw_overlay(
                    frame,
                    model_label,
                    detection,
                    pose,
                    mouth_distance,
                    left_distance,
                    right_distance,
                    hydration_state,
                    drink_detected,
                    fps,
                )
                if save_video and writer is None:
                    height, width = frame.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(save_video, fourcc, 30.0, (width, height))
                if writer:
                    writer.write(frame)
                if show:
                    if not window_configured:
                        resize_display_window(window_name, frame.shape, screen_ratio=0.70)
                        window_configured = True
                    cv2.imshow(window_name, frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
    finally:
        cap.release()
        if writer:
            writer.release()
        logger.close()
        pose_tracker.close()
        if show:
            cv2.destroyAllWindows()


def build_parser(model_label: str, object_model_path: str, log_path: str):
    parser = argparse.ArgumentParser(description=f"Hydration detector experiment: {model_label}")
    parser.add_argument("--source", default="0", help="Camera index or video path.")
    parser.add_argument("--object-model", default=object_model_path, help="YOLO object model path.")
    parser.add_argument("--log", default=log_path, help="Output CSV path.")
    parser.add_argument("--conf", type=float, default=0.10, help="YOLO object confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.45, help="YOLO object IoU threshold.")
    parser.add_argument("--no-show", action="store_true", help="Disable live OpenCV window.")
    parser.add_argument("--save-video", default=None, help="Optional annotated MP4 output path.")
    parser.add_argument("--drink-frames", type=int, default=8, help="Near-mouth frames required to register a drink.")
    parser.add_argument("--approach-frames", type=int, default=3, help="Near-mouth frames required for approach state.")
    parser.add_argument("--cooldown", type=float, default=10.0, help="Minimum seconds between drink events.")
    parser.add_argument(
        "--classes",
        default=",".join(sorted(DEFAULT_CLASS_NAMES)),
        help="Comma-separated hydration class names accepted in specialized models.",
    )
    return parser


def main(model_label: str, object_model_path: str, log_path: str):
    parser = build_parser(model_label, object_model_path, log_path)
    args = parser.parse_args()
    allowed_classes = {name.strip().lower() for name in args.classes.split(",") if name.strip()}
    run_detector(
        model_label=model_label,
        object_model_path=args.object_model,
        log_path=args.log,
        source=parse_source(args.source),
        conf=args.conf,
        iou=args.iou,
        show=not args.no_show,
        save_video=args.save_video,
        drink_frames=args.drink_frames,
        approach_frames=args.approach_frames,
        cooldown_seconds=args.cooldown,
        allowed_classes=allowed_classes,
    )
