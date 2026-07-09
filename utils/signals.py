# utils/signals.py

import numpy as np
from utils.normalizacion_registros import Registro_Max_Min, NormalizadorMargen

class Signal:
    def __init__(self, name, normalizer=None, rate=None):
        self.name = name
        self.raw = 0.0
        self.norm = 0.0
        self.normalizer = normalizer
        self.registro = Registro_Max_Min(name)
        self.last_sent_time = 0.0
        self.rate = rate

    def update(self, value):
        # --- ESCALAR ---
        if isinstance(value, (int, float, np.integer, np.floating)):
            value = float(value)
            self.raw = value
            self.registro.update(value)

            if self.normalizer and self.normalizer.activo:
                self.norm = self.normalizer.procesar(value)
            else:
                self.norm = value

        # --- VECTOR ---
        elif isinstance(value, (tuple, list, np.ndarray)):
            value = [float(v) for v in value]
            self.raw = value
            self.norm = value

        else:
            raise TypeError(
                f"Signal '{self.name}' recibió un tipo no soportado: {type(value)}"
            )

        return self.norm

    def reset(self):
        self.registro.reset()
        if self.normalizer:
            self.normalizer.activo = False

    def ready_to_send(self, now=None):
        if self.rate is None:
            return True

        return (now - self.last_sent_time) >= (1.0 / self.rate)

    def mark_sent(self, now=None):
        self.last_sent_time = now