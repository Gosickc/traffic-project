#coding=utf-8
"""
交通拥堵检测 - 独立运行版本
================================================================
检测道路拥堵情况：基于静止车辆占比判定四级拥堵（正常/轻度/中度/严重）
并在画面顶部绘制彩色状态条 + 文字信息。

支持：单个视频文件、视频文件夹、RTSP流
================================================================
"""
import os
import glob
import argparse
import cv2
import time
import queue
import threading
import json
import re
import math
from collections import deque
import numpy as np
from ultralytics import YOLO
from matplotlib.path import Path
from PIL import Image, ImageDraw, ImageFont

# ========== 常量定义 ==========
VIDEO_EXTENSIONS = ('.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv', '.webm', '.m4v')
VEHICLE_CLASS_IDS = {0, 1, 2, 3, 4, 7}

STATIONARY_THRESHOLD = 0.05
MOVING_THRESHOLD = 0.20
IOU_MATCH_THRESHOLD = 0.4

CONGESTION_MIN_VEHICLES = 7
CONGESTION_RATIO_LIGHT = 0.35
CONGESTION_RATIO_MODERATE = 0.55
CONGESTION_RATIO_SEVERE = 0.75
CONGESTION_CONFIRM_FRAMES = 2
CONGESTION_RELEASE_FRAMES = 5
CONGESTION_HISTORY_LEN = 10

ACCIDENT_IOU_MATCH = 0.25

class_names = ['car', 'taxi', 'truck', 'bus', 'danger', 'motor', 'person', 'trailer']
colors = np.array([
    [255, 0, 0],      # 0 car
    [255, 255, 0],    # 1 taxi
    [0, 165, 255],    # 2 truck
    [0, 255, 0],      # 3 bus
    [0, 0, 255],      # 4 danger
    [255, 0, 255],    # 5 motor
    [0, 255, 255],    # 6 person
    [180, 180, 180],  # 7 trailer
], dtype=np.float64)

# ========== CJK 字体缓存 ==========
_cached_font = None
_cached_font_size = None


def _get_cached_font(font_size):
    global _cached_font, _cached_font_size
    if _cached_font is not None and _cached_font_size == font_size:
        return _cached_font
    font = None
    font_paths = [
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/simsun.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    ]
    for font_path in font_paths:
        try:
            font = ImageFont.truetype(font_path, font_size)
            break
        except OSError:
            continue
    if font is None:
        font = ImageFont.load_default()
    _cached_font = font
    _cached_font_size = font_size
    return font


# ========== ROI 工具函数 ==========
def filter_boxes_in_roi(boxes, class_ids, roi_paths, im_w, im_h, vehicle_only=True):
    keep = []
    for i, (box, cls_id) in enumerate(zip(boxes, class_ids)):
        if vehicle_only and int(cls_id) not in VEHICLE_CLASS_IDS:
            continue
        cx = float((box[0] + box[2]) / 2.0)
        cy = float((box[1] + box[3]) / 2.0)
        cx = min(cx, int(im_w) - 1)
        cy = min(cy, int(im_h) - 1)
        if any(p.contains_point((cx, cy)) for p in roi_paths):
            keep.append(i)
    return keep


def calc_center(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def calc_diagonal(box):
    return math.sqrt((box[2] - box[0]) ** 2 + (box[3] - box[1]) ** 2) or 1


def boxes_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    a1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    a2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0


def match_boxes(cur_boxes, last_boxes, iou_threshold=ACCIDENT_IOU_MATCH):
    matches = []
    matched_last = set()
    matched_cur = set()
    for i, cb in enumerate(cur_boxes):
        if i in matched_cur:
            continue
        best_iou = iou_threshold
        best_j = -1
        for j, lb in enumerate(last_boxes):
            if j in matched_last:
                continue
            iou = boxes_iou(cb, lb)
            if iou > best_iou:
                best_iou = iou
                best_j = j
        if best_j >= 0:
            matches.append((i, best_j))
            matched_last.add(best_j)
            matched_cur.add(i)
    for i, cb in enumerate(cur_boxes):
        if i in matched_cur:
            continue
        cur_center = calc_center(cb)
        cb_diag = calc_diagonal(cb)
        best_dist = float('inf')
        best_j = -1
        for j, lb in enumerate(last_boxes):
            if j in matched_last:
                continue
            lb_center = calc_center(lb)
            dx = cur_center[0] - lb_center[0]
            dy = cur_center[1] - lb_center[1]
            dist = math.sqrt(dx * dx + dy * dy)
            lb_diag = calc_diagonal(lb)
            threshold = max(cb_diag, lb_diag)
            if dist < threshold and dist < best_dist:
                best_dist = dist
                best_j = j
        if best_j >= 0:
            matches.append((i, best_j))
            matched_last.add(best_j)
            matched_cur.add(i)
    unmatched_cur = [i for i in range(len(cur_boxes)) if i not in matched_cur]
    return matches, unmatched_cur


# ========== 拥堵检测器 ==========
class CongestionDetector:
    def __init__(self, fps=25, det_interval=5):
        self.fps = fps
        self.det_interval = det_interval
        self.time_per_det = det_interval / fps
        self.last_boxes = []
        self.last_centers = []
        self.is_congested = False
        self.current_level = 'normal'
        self.congested_frame_count = 0
        self.normal_frame_count = 0
        self.congestion_start_frame = None
        self.ratio_history = deque(maxlen=CONGESTION_HISTORY_LEN)
        self.frame_count = 0

    def reset(self):
        self.__init__(self.fps, self.det_interval)

    def get_level_name(self, ratio):
        if ratio >= CONGESTION_RATIO_SEVERE:
            return 'severe'
        elif ratio >= CONGESTION_RATIO_MODERATE:
            return 'moderate'
        elif ratio >= CONGESTION_RATIO_LIGHT:
            return 'light'
        return 'normal'

    def get_level_text(self, level=None):
        if level is None:
            level = self.current_level
        return {'severe': '严重拥堵', 'moderate': '中度拥堵',
                'light': '轻度拥堵', 'normal': '通行正常'}.get(level, '通行正常')

    def get_level_color(self, level=None):
        if level is None:
            level = self.current_level
        return {'severe': (0, 0, 255), 'moderate': (0, 165, 255),
                'light': (0, 215, 255), 'normal': (0, 255, 0)}.get(level, (0, 255, 0))

    def _filter_vehicles_in_roi(self, boxes, class_ids, roi_paths, im_w, im_h):
        keep_indices = filter_boxes_in_roi(boxes, class_ids, roi_paths, im_w, im_h, vehicle_only=True)
        car_boxes = []
        for idx in keep_indices:
            box = boxes[idx]
            car_boxes.append(box.tolist() if hasattr(box, 'tolist') else list(box))
        return car_boxes

    def _calc_stationary_ratio(self, cur_boxes, cur_centers):
        if len(self.last_boxes) == 0 or len(cur_boxes) == 0:
            return 0, len(cur_boxes)
        matches, _ = match_boxes(cur_boxes, self.last_boxes)
        count = 0
        for ci, li in matches:
            cc, lc = cur_centers[ci], self.last_centers[li]
            dist = math.sqrt((cc[0] - lc[0]) ** 2 + (cc[1] - lc[1]) ** 2)
            diag = calc_diagonal(cur_boxes[ci])
            if dist / diag < STATIONARY_THRESHOLD:
                count += 1
        return count, len(cur_boxes)

    def detect(self, boxes, class_ids, roi_paths, frame_count, im_w, im_h):
        car_boxes_in_roi = self._filter_vehicles_in_roi(boxes, class_ids, roi_paths, im_w, im_h)
        self.frame_count = frame_count
        info = {'total': len(car_boxes_in_roi), 'stationary': 0, 'ratio': 0.0,
                'level_text': self.get_level_text(), 'duration': 0,
                'color': self.get_level_color(), 'is_new': False, 'is_released': False,
                'bounding_boxes': car_boxes_in_roi}
        if len(car_boxes_in_roi) == 0:
            self.last_boxes = []
            self.last_centers = []
            self._update_normal_state(info)
            return self.is_congested, self.current_level, info
        cur_centers = [calc_center(b) for b in car_boxes_in_roi]
        s, t = self._calc_stationary_ratio(car_boxes_in_roi, cur_centers)
        ratio = s / t if t > 0 else 0
        self.ratio_history.append(ratio)
        self.last_boxes, self.last_centers = car_boxes_in_roi, cur_centers
        info['stationary'], info['ratio'] = s, ratio
        if t < CONGESTION_MIN_VEHICLES:
            self._update_normal_state(info)
            return self.is_congested, self.current_level, info
        level = self.get_level_name(ratio)
        if level != 'normal':
            self.congested_frame_count += 1
            self.normal_frame_count = 0
            if self.congested_frame_count >= CONGESTION_CONFIRM_FRAMES:
                if not self.is_congested:
                    self.is_congested = True
                    self.congestion_start_frame = frame_count
                    info['is_new'] = True
                self.current_level = level
        else:
            self._update_normal_state(info)
        if self.is_congested and self.congestion_start_frame is not None:
            info['duration'] = (frame_count - self.congestion_start_frame) * self.time_per_det
        info['level_text'] = self.get_level_text()
        info['color'] = self.get_level_color()
        return self.is_congested, self.current_level, info

    def _update_normal_state(self, info):
        self.congested_frame_count = 0
        self.normal_frame_count += 1
        if self.normal_frame_count >= CONGESTION_RELEASE_FRAMES:
            if self.is_congested:
                info['is_released'] = True
            self.is_congested = False
            self.current_level = 'normal'
            self.congestion_start_frame = None

    def get_summary(self):
        return {'is_congested': self.is_congested, 'level': self.current_level,
                'level_text': self.get_level_text(),
                'history_avg': sum(self.ratio_history) / len(self.ratio_history) if self.ratio_history else 0,
                'max_ratio': max(self.ratio_history) if self.ratio_history else 0}


# ========== CJK 标注渲染（仅拥堵信息） ==========
def render_cjk_annotations(image, cong_info=None):
    img_h, img_w = image.shape[:2]
    font_size = max(int(min(img_h, img_w) * 0.025), 16)
    font = _get_cached_font(font_size)

    pil_img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)

    if cong_info and cong_info.get('total', 0) > 0:
        bar_height = int(img_h * 0.055)
        level_text = cong_info.get('level_text', '')
        ratio = cong_info.get('ratio', 0)
        total = cong_info.get('total', 0)
        duration = cong_info.get('duration', 0)
        text = f'{level_text}  |  车辆:{total}  |  静止率:{ratio:.0%}'
        if duration > 0:
            text += f'  |  已持续:{duration:.0f}s'
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        text_x = (img_w - tw) // 2
        text_y = (bar_height - th) // 2
        draw.text((text_x, text_y), text, font=font, fill=(255, 255, 255))

    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


# ========== 参数解析 & 工具函数 ==========
def parser():
    p = argparse.ArgumentParser(description='交通拥堵检测 - 独立运行版本')
    p.add_argument("--model_path", type=str, default=r'E:\work\A1002\models\12best.pt', help='检测模型路径')
    p.add_argument("--video_path", type=str, default=r'E:\work\A1002\videos\test.mp4',
                   help='视频输入路径：支持单个视频文件、视频文件夹、或RTSP地址')
    p.add_argument('--conf_thr', type=float, default=0.25, help='目标检测置信度阈值')
    p.add_argument('--iou_thr', type=float, default=0.45, help='目标检测IOU阈值')
    p.add_argument('--det_interval', type=int, default=5, help='检测间隔帧数')
    p.add_argument('--report_path', type=str, default='./congestion_results', help='告警结果保存路径')
    p.add_argument('--roi_points', type=str, default=None,
                   help='ROI多边形坐标JSON，格式: \'{"pointList":[{"x":0,"y":0},...]}\'')
    p.add_argument('--save_interval', type=int, default=3,
                   help='定时保存间隔（秒），每隔N秒保存一张检测画面。0=不启用')
    p.add_argument('--output_video', type=str, default='./results/output.mp4',
                   help='输出视频文件路径（如 ./results/output.mp4）')
    return p.parse_args()


def get_video_sources(video_path):
    if video_path.lower().startswith(('rtsp://', 'rtmp://', 'http://', 'https://')):
        source_name = video_path.split('/')[-1] or 'stream'
        return [(video_path, source_name)], True
    if os.path.isdir(video_path):
        sources = []
        for ext in VIDEO_EXTENSIONS:
            pattern = os.path.join(video_path, f'*{ext}')
            for file_path in glob.glob(pattern):
                source_name = os.path.basename(file_path)
                sources.append((file_path, source_name))
        sources.sort(key=lambda x: x[1])
        return sources, False
    if os.path.isfile(video_path):
        source_name = os.path.basename(video_path)
        return [(video_path, source_name)], False
    raise ValueError(f"无效的视频路径: {video_path}")


def read_video_thread(video_source, frame_queue, max_queue_size=50, is_rtsp=False):
    cap = cv2.VideoCapture(video_source)
    if is_rtsp:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 3)
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if ret and frame is not None:
            if is_rtsp:
                while frame_queue.qsize() >= max_queue_size:
                    try:
                        frame_queue.get_nowait()
                    except queue.Empty:
                        break
            else:
                while frame_queue.qsize() >= max_queue_size:
                    time.sleep(0.01)
            frame_queue.put((frame_idx, frame))
            frame_idx += 1
        else:
            if is_rtsp:
                print("RTSP流断开，尝试重连...")
                time.sleep(1)
                cap.release()
                cap = cv2.VideoCapture(video_source)
                if is_rtsp:
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 3)
            else:
                break
    cap.release()
    frame_queue.put(None)


def get_default_roi(video_source, seg_path, is_rtsp=False):
    if not os.path.exists(seg_path):
        os.makedirs(seg_path)
    cap = cv2.VideoCapture(video_source)
    if is_rtsp:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 3)
    frame = None
    max_attempts = 30 if is_rtsp else 10
    for _ in range(max_attempts):
        ret, frame = cap.read()
        if ret and frame is not None:
            break
        time.sleep(0.1)
    cap.release()
    if frame is None:
        raise ValueError(f"无法读取视频: {video_source}")
    img_h, img_w = frame.shape[:2]
    roi_paths = []
    default_roi = [[0, 0], [0, img_h - 1], [img_w - 1, img_h - 1], [img_w - 1, 0]]
    points_np = np.array(default_roi, np.int32)
    cv2.polylines(frame, [points_np.reshape((-1, 1, 2))], isClosed=True, color=(0, 0, 255), thickness=4)
    roi_paths.append(Path(default_roi))
    cv2.imwrite(os.path.join(seg_path, 'default_roi.jpg'), frame)
    return roi_paths


def get_custom_roi(roi_points_json, seg_path, img_w, img_h):
    if not os.path.exists(seg_path):
        os.makedirs(seg_path)
    raw_str = roi_points_json.strip().strip("'\"")
    points_data = None
    try:
        points_data = json.loads(raw_str)
    except json.JSONDecodeError:
        nums = re.findall(r"[-+]?\d*\.?\d+(?:e[-+]?\d+)?", raw_str)
        coords = []
        for i in range(0, len(nums) - 1, 2):
            coords.append((float(nums[i]), float(nums[i + 1])))
        if coords:
            roi_points = coords
            roi_paths = [Path(roi_points)]
            return _save_custom_roi_vis(roi_paths, roi_points, seg_path, img_w, img_h)
    if points_data is not None:
        if isinstance(points_data, dict) and 'pointList' in points_data:
            raw = points_data['pointList']
        elif isinstance(points_data, list):
            raw = points_data
        else:
            raise ValueError(f"无法识别的ROI格式: {type(points_data)}")
        roi_points = [(float(p['x']), float(p['y'])) for p in raw]
    roi_paths = [Path(roi_points)]
    return _save_custom_roi_vis(roi_paths, roi_points, seg_path, img_w, img_h)


def _save_custom_roi_vis(roi_paths, roi_points, seg_path, img_w, img_h):
    vis_img = np.zeros((img_h, img_w, 3), dtype=np.uint8)
    pts_np = np.array(roi_points, dtype=np.int32).reshape((-1, 1, 2))
    cv2.polylines(vis_img, [pts_np], isClosed=True, color=(0, 0, 255), thickness=3)
    cv2.fillPoly(vis_img, [pts_np], color=(0, 0, 100))
    cv2.imwrite(os.path.join(seg_path, 'custom_roi.jpg'), vis_img)
    print(f"  自定义ROI: {len(roi_points)} 个顶点, 已保存可视化到 {seg_path}")
    return roi_paths


def nms_filter_overlap(boxes, scores, class_ids, iou_threshold=0.85):
    if len(boxes) <= 1:
        return boxes, scores, class_ids
    order = np.argsort(scores)[::-1]
    keep = []
    while len(order) > 0:
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        w = np.maximum(0, xx2 - xx1)
        h = np.maximum(0, yy2 - yy1)
        inter = w * h
        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_rest = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        union = area_i + area_rest - inter
        iou = inter / np.maximum(union, 1e-6)
        order = rest[iou <= iou_threshold]
    return boxes[keep], scores[keep], class_ids[keep]


def draw_box(image, box, color, thickness=2):
    x1, y1, x2, y2 = box.astype(int)
    return cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)


def draw_detections(image, boxes, scores, class_ids):
    det_img = image.copy()
    for class_id, box, score in zip(class_ids, boxes, scores):
        class_id = int(class_id)
        color = colors[class_id]
        color = [int(c) for c in color]
        draw_box(det_img, box, color)
    return det_img


# ========== 主处理流程 ==========
def process_video(video_source, source_name, args, model, is_rtsp=False):
    print("\n" + "=" * 50)
    print(f"[拥堵检测] Processing: {source_name}")
    print("=" * 50)

    video_basename = os.path.splitext(source_name)[0]
    video_report_path = os.path.join(args.report_path, video_basename)
    os.makedirs(video_report_path, exist_ok=True)
    video_roi_path = os.path.join(video_report_path, 'roi_vis')
    os.makedirs(video_roi_path, exist_ok=True)

    if args.roi_points:
        cap_size = cv2.VideoCapture(video_source)
        ret_tmp, frame_tmp = cap_size.read()
        if ret_tmp and frame_tmp is not None:
            tmp_h, tmp_w = frame_tmp.shape[:2]
        else:
            tmp_w, tmp_h = 1920, 1080
        cap_size.release()
        print("Using custom ROI from --roi_points...")
        roi_paths = get_custom_roi(args.roi_points, video_roi_path, tmp_w, tmp_h)
    else:
        print("Using full-frame ROI...")
        roi_paths = get_default_roi(video_source, video_roi_path, is_rtsp)
    print(f"ROI ready: {len(roi_paths)} region(s)")

    cap_temp = cv2.VideoCapture(video_source)
    fps = cap_temp.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25
    vw = int(cap_temp.get(cv2.CAP_PROP_FRAME_WIDTH))
    vh = int(cap_temp.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap_temp.release()
    print(f"视频帧率: {fps:.2f}, 分辨率: {vw}x{vh}")

    video_writer = None
    if args.output_video:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        os.makedirs(os.path.dirname(args.output_video) or '.', exist_ok=True)
        video_writer = cv2.VideoWriter(args.output_video, fourcc, fps, (vw, vh))
        print(f"输出视频: {args.output_video} ({vw}x{vh}, {fps:.2f}fps)")

    congestion_detector = CongestionDetector(fps=fps, det_interval=args.det_interval)
    last_congestion_save = -1
    last_periodic_save_time = time.time() if args.save_interval > 0 else None

    frame_queue = queue.Queue()
    video_thread = threading.Thread(
        target=read_video_thread,
        args=(video_source, frame_queue, 50, is_rtsp)
    )
    video_thread.start()

    while True:
        try:
            item = frame_queue.get(timeout=5)
            if item is None:
                print(f"[拥堵检测] {source_name} 处理完成!")
                break

            frame_idx, frame = item
            img_w, img_h = frame.shape[1], frame.shape[0]
            boxes = np.array([])
            scores = np.array([])
            class_ids = np.array([])


            if frame_idx % args.det_interval == 0:
                results = model(frame, conf=args.conf_thr, iou=args.iou_thr)

                if results and len(results) > 0:
                    result = results[0]
                    boxes = result.boxes.xyxy.cpu().numpy() if result.boxes is not None else np.array([])
                    scores = result.boxes.conf.cpu().numpy() if result.boxes is not None else np.array([])
                    class_ids = result.boxes.cls.cpu().numpy() if result.boxes is not None else np.array([])
                else:
                    boxes = np.array([])
                    scores = np.array([])
                    class_ids = np.array([])

                keep = filter_boxes_in_roi(boxes, class_ids, roi_paths, img_w, img_h, vehicle_only=False)
                if keep:
                    boxes = boxes[keep]
                    scores = scores[keep]
                    class_ids = class_ids[keep]
                else:
                    boxes = np.array([])
                    scores = np.array([])
                    class_ids = np.array([])

                if len(boxes) > 1:
                    boxes, scores, class_ids = nms_filter_overlap(boxes, scores, class_ids, iou_threshold=0.5)

            frame_out = frame

            if len(boxes) > 0:
                combined_img = draw_detections(frame, boxes, scores, class_ids)
                print(f"[拥堵检测] fps={fps}, frame={frame_idx}, vehicles={len(boxes)}")

                is_congested, level, cong_info = \
                    congestion_detector.detect(boxes, class_ids, roi_paths, frame_idx, img_w, img_h)
                has_congestion_change = cong_info.get('is_new', False) or cong_info.get('is_released', False)

                if cong_info.get('total', 0) > 0:
                    bar_height = int(combined_img.shape[0] * 0.055)
                    overlay = combined_img.copy()
                    cv2.rectangle(overlay, (0, 0), (combined_img.shape[1], bar_height),
                                  cong_info.get('color', (0, 255, 0)), -1)
                    cv2.addWeighted(overlay, 0.7, combined_img, 0.3, 0, combined_img)

                combined_img = render_cjk_annotations(
                    combined_img,
                    cong_info=cong_info if cong_info.get('total', 0) > 0 else None,
                )
                frame_out = combined_img

                need_save = has_congestion_change
                if need_save:
                    current_time = time.time()
                    formatted_time = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime(current_time))
                    ms = int((current_time % 1) * 1000)
                    tag = '拥堵开始' if cong_info.get('is_new', False) else '拥堵解除' if cong_info.get('is_released', False) else '拥堵持续'
                    res_name = f'congestion_{tag}_{formatted_time}_{ms:03d}.jpg'
                    res_path = os.path.join(video_report_path, res_name)
                    cv2.imwrite(res_path, combined_img)
                    print(f"[{tag}] Saved: {res_path}")

                elif is_congested and frame_idx - last_congestion_save >= 120:
                    last_congestion_save = frame_idx
                    current_time = time.time()
                    formatted_time = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime(current_time))
                    ms = int((current_time % 1) * 1000)
                    res_name = f'congestion_拥堵持续_{formatted_time}_{ms:03d}.jpg'
                    res_path = os.path.join(video_report_path, res_name)
                    cv2.imwrite(res_path, combined_img)

                if (args.save_interval > 0 and last_periodic_save_time is not None
                        and time.time() - last_periodic_save_time >= args.save_interval):
                    last_periodic_save_time = time.time()
                    current_time = time.time()
                    formatted_time = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime(current_time))
                    ms = int((current_time % 1) * 1000)
                    res_name = f'congestion_定时_{formatted_time}_{ms:03d}.jpg'
                    res_path = os.path.join(video_report_path, res_name)
                    cv2.imwrite(res_path, combined_img)
                    print(f"[定时] Saved: {res_path}")

            if video_writer is not None:
                video_writer.write(frame_out)

        except queue.Empty:
            if is_rtsp:
                print("Waiting for RTSP stream...")
                continue
            else:
                print(f"[拥堵检测] {source_name} done (queue timeout)!")
                break

    if video_writer is not None:
        video_writer.release()
        print(f"输出视频已保存: {args.output_video}")
    video_thread.join(timeout=5)


def main(args):
    print("=" * 50)
    print("交通拥堵检测系统 - 独立运行版本")
    print("=" * 50)
    print(f"Arguments: {args}")
    print("=" * 50)

    print("Parsing video sources...")
    try:
        sources, is_rtsp = get_video_sources(args.video_path)
    except ValueError as e:
        print(f"Error: {e}")
        return

    if not sources:
        print("No valid video sources found!")
        return

    print(f"Found {len(sources)} source(s):")
    for i, (path, name) in enumerate(sources, 1):
        print(f"  {i}. {name}")

    os.makedirs(args.report_path, exist_ok=True)

    print("\nLoading detection model...")
    model = YOLO(args.model_path)
    print("Detection model loaded")


    for video_source, source_name in sources:
        process_video(video_source, source_name, args, model, is_rtsp)

    print("\n" + "=" * 50)
    print("所有视频拥堵检测完成!")
    print("=" * 50)


if __name__ == '__main__':
    args = parser()
    main(args)