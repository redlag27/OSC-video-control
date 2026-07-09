# config/kalman_config.py
import yaml
from pathlib import Path
import time

class KalmanConfig:
    def __init__(self):
        # valores por defecto
        self.kP_min = 0.998
        self.kP_max = 6.015
        self.kR_min = 0.56
        self.kR_max = 0.6633

    def to_dict(self):
        return {
            "kP_min": self.kP_min,
            "kP_max": self.kP_max,
            "kR_min": self.kR_min,
            "kR_max": self.kR_max
        }

    def guardar_yaml(self, nombre=None):
        if nombre is None:
            nombre = time.strftime("kalman_%Y%m%d_%H%M%S")
        path = Path("config") / f"{nombre}.yaml"
        with open(path, "w") as f:
            yaml.dump({"kalman": self.to_dict()}, f, sort_keys=False)
        print(f"Kalman guardado en {path}")

    def editar(self, clave, valor):
        if hasattr(self, clave):
            setattr(self, clave, float(valor))
        else:
            raise KeyError(f"Parámetro desconocido: {clave}")