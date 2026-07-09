# main.py
import time
import cv2
import argparse
import os

from camera_utils.camera import Camera
from vision.centro_masa import CentroMasa
from teclado.keyboard import KeyboardHandler
from config.kalman_config import KalmanConfig

from signals_module import SignalsManager
from utils.frame_utils import dividir_en_cuadrantes, FrameCalibrator
from osc.osc_module import OSCManager

OSC_IP = "127.0.0.1"
OSC_PORT = 8000
N_QUADRANTES = 1

def main():
    def parse_args():
        parser = argparse.ArgumentParser(description="OSC Video Control")

        parser.add_argument(
            "--video",
            type=str,
            help="Ruta a archivo de vídeo"
        )

        parser.add_argument(
            "--loop",
            action="store_true",
            help="Repetir vídeo en bucle"
        )

        return parser.parse_args()

    args = parse_args()
    if args.video and not os.path.exists(args.video):
        print("El archivo de vídeo no existe")
        exit(1)

    # --- Inicialización cámara ---
    if args.video:
        print(f"Usando vídeo: {args.video}")
        camara = Camera(args.video, loop_video=args.loop)
    else:
        print("Usando webcam")
        camara = Camera(0, 640, 480, cv2.CAP_DSHOW)

    current_source = args.video if args.video else 0
    video_path = args.video
    loop_video = args.loop

    def crear_camara(source):
        if isinstance(source, str):
            return Camera(source, loop_video=loop_video)
        else:
            return Camera(0, 640, 480, cv2.CAP_DSHOW)

    # --- Inicialización centro de masa por cuadrante ---
    kalman_config = KalmanConfig()
    cms = [CentroMasa(config_kalman=kalman_config.to_dict()) for _ in range(N_QUADRANTES)]

    # --- Calibrador ---
    calibrador = FrameCalibrator(camara,cms, N_QUADRANTES)

    # --- Inicialización de señales ---
    signals_manager = SignalsManager(n_quadrants=N_QUADRANTES)

    # --- Inicialización OSC ---
    osc_manager = OSCManager(ip=OSC_IP, port=OSC_PORT)
    osc_manager.register_signals([q.out for q in signals_manager.quadrants])

    # --- Inicialización teclado ---
    keyboard = KeyboardHandler()

    prev_time = time.time()
    fps_video = camara.get_fps() if camara.is_video_file() else 0

    def toggle_source():
        nonlocal camara, current_source, prev_time, fps_video

        camara.release()

        if isinstance(current_source, int) and video_path:
            current_source = video_path
        else:
            current_source = 0

        camara = crear_camara(current_source, loop_video)

        fps_video = camara.get_fps() if isinstance(current_source, str) else 0

        prev_time = time.time()

    keyboard.register("n", signals_manager.calibrar_normalizadores)
    keyboard.register("r", signals_manager.reset_all)
    keyboard.register("c", calibrador.calibrar_ruido)
    keyboard.register("i", signals_manager.imprimir_registros)
    keyboard.register("v", toggle_source)

    # Aquí puedes agregar más atajos, como guardar/configurar Kalman u OSC
    # keyboard.register("k", editar_kalman)
    # keyboard.register("g", guardar_kalman_yaml)

    def imprime_menu():
        print("--- BIENVENIDO A OSC VIDEO CONTROL ---:\nPulsa una de las siguientes teclas:",
            "\n[r] Para reiniciar los registros de normalización",
            "\n[c] Para calibrar los niveles de ruido sin movimiento",
            "\n[n] Para activar la normalización de las señales [mínimo, máximo] a rango [0,1]",
            "\n[k] Para editar los parámetros del filtro Kalman",
            "\n[g] Para guardar la configuración en un archivo .yaml"
            "\n[i] Para ver los valores almacenados en registros de señal (mínimo y máximo)",
            "\n[o] Para configurar el puerto OSC y la dirección IP",
            "\n[v] Para conmutar entre cámara y archivo de vídeo",
            "\n[q] Para salir del programa"
    )

    imprime_menu()

    try:
        
        while True:
            # --- Captura de frame ---
            ret, frame = camara.read()
            if frame is None:
                print("Falló la cámara. Saliendo...")
                break

            # --- Calcular delta time ---
            now = time.time()
            if fps_video > 0:
                dt = 1.0/fps_video
            else:
                dt = now - prev_time
            prev_time = now
            # --- Dividir en cuadrantes
            #cuadrantes = dividir_en_cuadrantes()

            # --- Actualizar señales ---
            signals_manager.actualizar_valores([frame], cms, dt)

            # --- Enviar OSC ---
            osc_manager.send_all([q.out for q in signals_manager.quadrants], timestamp=now)

            # --- Revisar teclado ---
            retorno = keyboard.check()
            if retorno is not None:
                prev_time = retorno

            if keyboard.quit:
                break

    except KeyboardInterrupt:
        print("Saliendo...")

    finally:
        camara.release()

if __name__ == "__main__":
    main()

    