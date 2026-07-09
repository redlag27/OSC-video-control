# camera_utils/camera.py

import cv2
import time
import numpy as np

class Camera:
    def __init__(self, index=0, width=None, height=None, backend=None, loop_video=False):
        self.index = index
        self.width = width
        self.height = height
        self.loop_video = loop_video
        self.cap = cv2.VideoCapture(index, backend) if backend else cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError("No se pudo abrir la cámara")

        if isinstance(index, int):
            if width:
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            if height:
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        self.prev_frame = self._get_valid_frame()

    def _get_valid_frame(self, retries=5, delay=0.05):
        for _ in range(retries):
            ret, frame = self.cap.read()
            if ret and frame is not None:
                return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            time.sleep(delay)
        self.cap.release()
        raise RuntimeError("La cámara no entrega frames válidos")

    def get_fps(self):
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        return fps if fps > 0 else 0
        
    def is_video_file(self):
        return isinstance(self.index, str)

    def read(self):
        ret, frame = self.cap.read()
        if not ret or frame is None:
            # Si es vídeo y queremos loop
            if isinstance(self.index, str) and self.loop_video:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = self.cap.read()
            else:
                return False, None
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        diff = cv2.absdiff(gray, self.prev_frame).astype(np.float32)
        self.prev_frame = gray
        return gray, diff

    def release(self):
        self.cap.release()
        cv2.destroyAllWindows()

