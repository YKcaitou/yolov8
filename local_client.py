import sys
import os
import requests
import cv2
from PyQt5.QtWidgets import *
from PyQt5.QtCore import *
from PyQt5.QtGui import *

# 配置
BASE_URL = "http://127.0.0.1:5214"
CACHE_DIR = "./local_cache"
os.makedirs(CACHE_DIR, exist_ok=True)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("云端分段播放器 - 全线程无卡死版")
        self.setFixedSize(1280, 760)
        self.setStyleSheet("background:#1e1e2e; color:white;")

        # 视频显示
        self.video_label = QLabel()
        self.video_label.setFixedSize(1280, 720)
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setStyleSheet("background:#2d2d44; border:1px solid #666;")
        self.video_label.setText("📹 点击按钮播放下一个片段")

        # 按钮
        self.play_btn = QPushButton("▶️ 播放下一个片段")
        self.play_btn.setFixedHeight(40)
        self.play_btn.clicked.connect(self.start_play)
        self.play_btn.setStyleSheet("font-size:14px; background:#00ff00; color:black; border:none; border-radius:4px;")

        # 布局
        w = QWidget()
        lo = QVBoxLayout()
        lo.addWidget(self.video_label)
        lo.addWidget(self.play_btn)
        w.setLayout(lo)
        self.setCentralWidget(w)

        self.current_seg = 0
        self.play_thread = None

    def start_play(self):
        self.play_btn.setEnabled(False)
        self.video_label.setText("🔄 正在准备播放...")
        # 所有播放操作全放到子线程，主线程只刷新UI
        self.play_thread = PlayThread(self.current_seg, BASE_URL, CACHE_DIR)
        self.play_thread.frame_signal.connect(self.show_frame)
        self.play_thread.status_signal.connect(self.update_status)
        self.play_thread.finished_signal.connect(self.play_finish)
        self.play_thread.start()

    def show_frame(self, pixmap):
        self.video_label.setPixmap(pixmap)

    def update_status(self, text):
        self.video_label.setText(text)

    def play_finish(self, success):
        self.play_btn.setEnabled(True)
        if success:
            self.current_seg += 1
            self.video_label.setText(f"✅ 片段{self.current_seg - 1}播放完成，点击继续")
        else:
            self.video_label.setText("❌ 播放失败，点击重试")


# 播放子线程：下载+解码+帧读取全在这里，主线程完全不阻塞
class PlayThread(QThread):
    frame_signal = pyqtSignal(QPixmap)
    status_signal = pyqtSignal(str)
    finished_signal = pyqtSignal(bool)

    def __init__(self, seg_num, base_url, cache_dir):
        super().__init__()
        self.seg_num = seg_num
        self.base_url = base_url
        self.cache_dir = cache_dir

    def run(self):
        try:
            # 1. 查询云端进度
            self.status_signal.emit("🔄 正在查询云端进度...")
            res = requests.get(f"{self.base_url}/progress", timeout=3)
            total = res.json()["total_segments"]
            if self.seg_num >= total:
                self.status_signal.emit(f"✅ 已播到最新，等待云端处理...(已处理{total}个片段)")
                self.finished_signal.emit(False)
                return

            # 2. 下载片段
            self.status_signal.emit(f"🔄 正在下载片段{self.seg_num}...")
            seg_res = requests.get(f"{self.base_url}/segment/{self.seg_num}", timeout=10)
            path = os.path.join(self.cache_dir, f"seg_{self.seg_num}.mp4")
            with open(path, "wb") as f:
                f.write(seg_res.content)

            # 3. 打开视频播放
            self.status_signal.emit(f"🎬 正在播放片段{self.seg_num}...")
            cap = cv2.VideoCapture(path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            delay = int(1000 / fps)

            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                # 转Qt画面
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w, ch = frame.shape
                qimg = QImage(frame.data, w, h, ch * w, QImage.Format_RGB888)
                pix = QPixmap.fromImage(qimg).scaled(1280, 720, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                self.frame_signal.emit(pix)
                # 控制帧率
                self.msleep(delay)

            cap.release()
            os.remove(path)
            self.finished_signal.emit(True)

        except Exception as e:
            self.status_signal.emit(f"❌ 错误：{str(e)}")
            self.finished_signal.emit(False)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())