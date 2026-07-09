# signals_module.py

from utils.signals import Signal
from utils.normalizacion_registros import NormalizadorMargen
from gestural.energy_accumulator import EnergyCapacitorC
from typing import Dict
import numpy as np

RAW_TEMPLATE = {
    "e": dict(norm=(0.08, 0.05)),
    "delta_e": dict(norm=(0.08, 0.05)),
    "ma": dict(norm=(0.08, 0.05)),
    "delta_ma": dict(norm=(0.08, 0.05)),
}

OUT_TEMPLATE = {
    "energia_rapida": dict(rate=24, norm=None),
    "cantidad_movimiento_lento": dict(rate=12, norm=None),
    "pos_x": dict(rate=20, norm=(0.015, 0.015)),
    "pos_y": dict(rate=20, norm=(0.015,0.015)),
    "cantidad_movimiento_medio": dict(rate=20, norm=None),
    "luma_var": dict(rate=20, norm=(0.02, 0.02)),
    "v_abs_cm": dict(rate=32, norm=(0.05, 0.15)),
    "energia_media": dict(rate=20, norm=None),
}

class QuadrantSignals:
    def __init__(self, idx: int):
        self.idx = idx
        self.raw: Dict[str, Signal] = {}
        self.out: Dict[str, Signal] = {}
        self.acumuladores: Dict[str, EnergyCapacitorC] = {}
        self._crear_senales()
        self._crear_acumuladores()

    def _crear_senales(self):
        for name, cfg in RAW_TEMPLATE.items():
            norm = None
            if cfg["norm"]:
                norm = NormalizadorMargen(*cfg["norm"])
            self.raw[name] = Signal(f"{name}_{self.idx}", normalizer=norm)

        for name, cfg in OUT_TEMPLATE.items():
            norm = None
            if cfg["norm"]:
                norm = NormalizadorMargen(*cfg["norm"])
            self.out[name] = Signal(f"{name}_{self.idx}", normalizer=norm, rate=cfg["rate"])

    def _crear_acumuladores(self):
        self.acumuladores = {
            "e_rapido"  :  EnergyCapacitorC(decay=0.9291, gain=0.141, max_value=1.0),
            "e_medio"   :  EnergyCapacitorC(decay=0.9426, gain=0.057, max_value=1.0),
            "ma_medio"  :  EnergyCapacitorC(decay=0.9493, gain=0.051, max_value=1.0),
            "ma_lento"  :  EnergyCapacitorC(decay=0.9619, gain=0.033, max_value=1.0),
        }

    def reset(self):
        for s in self.raw.values():
            s.reset()
        for s in self.out.values():
            s.reset()


class SignalsManager:
    def __init__(self, n_quadrants=4):
        self.quadrants = [QuadrantSignals(i+1) for i in range(n_quadrants)]

    def reset_all(self):
        for q in self.quadrants:
            q.reset()

    def calibrar_normalizadores(self):
        for q in self.quadrants:
            for s in q.raw.values():
                if s.normalizer:
                    s.normalizer.calibrar(s.registro.min, s.registro.max)
                    print(f"Registro {s.name}:\n"
                    f"\t·valores en bruto [{s.registro.min:.4f}, {s.registro.max:.4f}] normalizados a [0,1]"
                    )
            for s in q.out.values():
                if s.normalizer:
                    s.normalizer.calibrar(s.registro.min, s.registro.max)
                    print(f"Registro {s.name}:\n"
                    f"\t·valores en bruto [{s.registro.min:.4f}, {s.registro.max:.4f}] normalizados a [0,1]"
                    )

    def imprimir_registros(self):
        """Imprime los valores mínimo y máximo de cada señal RAW por cuadrante"""
        for q in self.quadrants:
            for s in q.raw.values():
                s.registro.imprime()
            for s in q.out.values():
                s.registro.imprime()

    def actualizar_valores(self, quadrantes_data, cms, dt):
        for i, q in enumerate(self.quadrants):
            frame = quadrantes_data[i]
            resultados = cms[i].update(frame, dt)

            # actualizar raw
            q.raw["e"].update(resultados.energy)
            q.raw["delta_e"].update(resultados.delta_energy)
            q.raw["ma"].update(resultados.motion_amount)
            q.raw["delta_ma"].update(resultados.delta_motion_amount)

            # actualizar acumuladores
            e_r  = q.acumuladores["e_rapido"].update(q.raw["e"].norm)
            e_m = q.acumuladores["e_medio"].update(q.raw["e"].norm)
            ma_m = q.acumuladores["ma_medio"].update(q.raw["ma"].norm)
            ma_l = q.acumuladores["ma_lento"].update(q.raw["ma"].norm)

            # actualizar out
            q.out["energia_rapida"].update(e_r)
            q.out["energia_media"].update(e_m)
            q.out["cantidad_movimiento_medio"].update(ma_m)
            q.out["cantidad_movimiento_lento"].update(ma_l)
            q.out["pos_x"].update(resultados.cx)
            q.out["pos_y"].update(resultados.cy)
            q.out["luma_var"].update(np.var(frame.astype(np.float32)/255.0))
            q.out["v_abs_cm"].update(resultados.v_abs)

 