import cv2
import numpy as np
import torch
import time
from tqdm import tqdm
from ultralytics import YOLO
from boxmot import StrongSort

# ===================== 【核心配置项，按需修改】 =====================
INPUT_VIDEO_PATH = "/root/test.mp4"  # 源视频路径
OUTPUT_VIDEO_PATH = "/root/track_result_40s.mp4"  # 40秒处理结果保存路径
MODEL_PATH = "/root/best.pt"  # YOLO模型路径
REID_WEIGHTS_PATH = "/root/osnet_x0_25_market1501.pt"  # 跟踪器权重
DEVICE = "cuda:0"  # 4090显卡设备
PROCESS_DURATION = 40  # 🔥 只处理前40秒，固定值！

# ===================== 1. 加载模型+极致优化（4090专属） =====================
print("=" * 60)
print("🔄 加载YOLO检测模型...")
model = YOLO(MODEL_PATH).to(DEVICE)
model.fuse()  # 模型融合，提速
model.eval()
torch.set_grad_enabled(False)  # 关闭梯度计算，再提速30%
print("✅ YOLO模型加载完成 · 4090极速模式已开启")

print("\n🔄 初始化StrongSORT跟踪器...")
tracker = StrongSort(
    reid_weights=REID_WEIGHTS_PATH,
    half=True,
    device=DEVICE,
    max_age=30,
    n_init=2
)
print("✅ 跟踪器初始化完成")

# ===================== 2. 读取源视频+计算40秒目标帧数 =====================
print("\n🔄 读取源视频信息...")
cap = cv2.VideoCapture(INPUT_VIDEO_PATH)
if not cap.isOpened():
    print(f"❌ 错误：源视频无法打开 {INPUT_VIDEO_PATH}")
    exit(1)

# 获取视频基础参数
VIDEO_FPS = cap.get(cv2.CAP_PROP_FPS)
VIDEO_WIDTH = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
VIDEO_HEIGHT = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
TOTAL_FRAMES = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

# 🔥 核心计算：40秒对应的总帧数（只处理这个范围内）
TARGET_FRAMES = int(VIDEO_FPS * PROCESS_DURATION)
# 避免目标帧数超过视频总帧数（如果视频本身不足40秒，就处理完整视频）
TARGET_FRAMES = min(TARGET_FRAMES, TOTAL_FRAMES)

print(f"✅ 源视频信息：{VIDEO_WIDTH}x{VIDEO_HEIGHT} | {VIDEO_FPS}帧/秒 | 总帧数：{TOTAL_FRAMES}")
print(f"🎯 处理范围：前{PROCESS_DURATION}秒（共{TARGET_FRAMES}帧）")

# ===================== 3. 初始化视频写入器 =====================
fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # MP4编码，兼容性拉满
video_writer = cv2.VideoWriter(
    OUTPUT_VIDEO_PATH,
    fourcc,
    VIDEO_FPS,
    (VIDEO_WIDTH, VIDEO_HEIGHT)
)

# ===================== 4. 全局统计变量 =====================
current_frame_idx = 0  # 当前处理的帧号
next_vehicle_id = 1  # 不重复车辆ID（从1开始递增）
vehicle_id_map = {}  # 跟踪器ID → 固定车辆ID映射
fps_history = []  # 平滑FPS计算（避免数值跳动）
MAX_FPS_HISTORY = 10  # 保留最近10帧FPS数据

# ===================== 5. 核心处理循环（只跑40秒） =====================
print("\n" + "=" * 60)
print(f"🚀 开始处理【前40秒】视频，RTX4090全速运行...")
progress_bar = tqdm(total=TARGET_FRAMES, desc="处理进度", unit="帧", colour="green")
total_start_time = time.time()

while True:
    # 🔥 终止条件1：处理完40秒目标帧数，直接结束
    if current_frame_idx >= TARGET_FRAMES:
        break

    frame_start_time = time.time()
    ret, frame = cap.read()
    if not ret:
        break  # 视频提前结束，兜底退出
    current_frame_idx += 1

    # -------------------- 5.1 YOLO极速推理（只检测车辆） --------------------
    try:
        results = model.predict(
            frame,
            classes=[0, 2],  # 0=人，2=车（按需保留，只留[2]就是只检测车辆）
            conf=0.35,
            verbose=False,
            device=DEVICE,
            half=True,
            imgsz=640,
            agnostic_nms=True
        )
    except Exception as e:
        # 推理失败兜底，写入原始帧不中断
        video_writer.write(frame)
        progress_bar.update(1)
        continue

    # -------------------- 5.2 解析检测框（适配跟踪器6列格式） --------------------
    dets = []
    for r in results:
        if r.boxes is not None:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = box.conf[0].cpu().numpy()
                cls = box.cls[0].cpu().numpy()
                dets.append([x1, y1, x2, y2, conf, cls])
    dets = np.array(dets) if dets else np.empty((0, 6))

    # -------------------- 5.3 多目标跟踪 --------------------
    try:
        tracks = tracker.update(dets, frame)
    except Exception as e:
        tracks = []

    # -------------------- 5.4 实时统计数据计算 --------------------
    current_car_num = len(tracks)  # 当前帧车辆数
    total_car_num = next_vehicle_id - 1  # 累计不重复车辆数
    # 平滑计算FPS（避免单帧波动导致数值跳动）
    frame_cost = time.time() - frame_start_time
    current_fps = 1 / frame_cost if frame_cost > 0 else 0
    fps_history.append(current_fps)
    if len(fps_history) > MAX_FPS_HISTORY:
        fps_history.pop(0)
    smooth_fps = sum(fps_history) / len(fps_history)
    # 40秒内处理进度（按目标帧数计算）
    progress = (current_frame_idx / TARGET_FRAMES) * 100

    # -------------------- 5.5 绘制车辆框+固定ID --------------------
    for t in tracks:
        try:
            track_id = int(t[4])
            # 分配唯一固定ID（保证全程不重复、不跳号）
            if track_id not in vehicle_id_map:
                vehicle_id_map[track_id] = next_vehicle_id
                next_vehicle_id += 1
            fixed_id = vehicle_id_map[track_id]
            # 画绿色框+ID文字
            x1, y1, x2, y2 = map(int, t[:4])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame, f"ID:{fixed_id}", (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
            )
        except Exception as e:
            continue

    # -------------------- 5.6 叠加统计信息（左上角，不遮挡车辆） --------------------
    # 半透明黑色背景（让文字更清晰，不影响画面）
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (420, 200), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)

    # 统计文字（白色字体，清晰可见）
    text_color = (255, 255, 255)
    font_size = 0.6
    line_height = 32
    base_y = 40

    cv2.putText(frame, f"进度: {progress:.1f}%", (20, base_y), cv2.FONT_HERSHEY_SIMPLEX, font_size, text_color, 2)
    cv2.putText(frame, f"帧号: {current_frame_idx}/{TARGET_FRAMES}", (20, base_y + line_height),
                cv2.FONT_HERSHEY_SIMPLEX, font_size, text_color, 2)
    cv2.putText(frame, f"当前车辆: {current_car_num}", (20, base_y + line_height * 2), cv2.FONT_HERSHEY_SIMPLEX,
                font_size, text_color, 2)
    cv2.putText(frame, f"累计车辆: {total_car_num}", (20, base_y + line_height * 3), cv2.FONT_HERSHEY_SIMPLEX,
                font_size, text_color, 2)
    cv2.putText(frame, f"实时FPS: {smooth_fps:.1f}", (20, base_y + line_height * 4), cv2.FONT_HERSHEY_SIMPLEX,
                font_size, text_color, 2)

    # -------------------- 5.7 写入40秒结果视频 --------------------
    video_writer.write(frame)
    progress_bar.update(1)

# ===================== 6. 处理完成+收尾统计 =====================
progress_bar.close()
cap.release()
video_writer.release()
total_cost_time = time.time() - total_start_time
avg_fps = TARGET_FRAMES / total_cost_time if total_cost_time > 0 else 0

# 打印最终统计（清晰展示40秒处理结果）
print("\n" + "=" * 60)
print("✅ 【前40秒】视频处理完成！")
print(f"📁 结果视频路径：{OUTPUT_VIDEO_PATH}")
print(f"⏱️  处理耗时：{total_cost_time:.2f}秒")
print(f"⚡ 平均处理FPS：{avg_fps:.1f}")
print(f"🚗 40秒内累计跟踪车辆：{total_car_num} 辆")
print("=" * 60)