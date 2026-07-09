# utils/frame_utils.py
import numpy as np
import time
from typing import List

def dividir_en_cuadrantes(frame: np.ndarray) -> List[np.ndarray]:
    """
    Divide un frame en 4 cuadrantes:
        q1 | q2
        -----
        q3 | q4
    Devuelve una lista [q1, q2, q3, q4].
    """
    h, w = frame.shape[:2]
    h2, w2 = h // 2, w // 2

    q1 = frame[0:h2, 0:w2]      # arriba izquierda
    q2 = frame[0:h2, w2:w]      # arriba derecha
    q3 = frame[h2:h, 0:w2]      # abajo izquierda
    q4 = frame[h2:h, w2:w]      # abajo derecha

    return [q1, q2, q3, q4]

class FrameCalibrator:
    def __init__(self, camera, centro_masas, n_quadrants=4):
        self.camera = camera
        self.cms = centro_masas
        self.n_quadrants = n_quadrants

    def calibrar_ruido(self, duracion_seg=3.0, fps=30):
        n_frames = int(duracion_seg * fps)

        print("Calibrando ruido. No te muevas delante de la cámara.")
        time.sleep(2)
        for cm in self.cms:
            cm.iniciar_calibracion_ruido()

        prev_time = time.time()
        for _ in range(n_frames):
            _, diff = self.camera.read()
            quadrantes = dividir_en_cuadrantes(diff)

            now = time.time()
            dt = now - prev_time
            prev_time = now

            for j in range(self.n_quadrants):
                self.cms[j].update(quadrantes[j], dt)
            print(".", end="", flush=True)
        print()

        for cm in self.cms:
            cm.finalizar_calibracion_ruido()

        return prev_time