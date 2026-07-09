# utils/normalizacion_registros.py
import numpy as np 

class NormalizadorMargen:
    def __init__(self, margen_inf=0.1, margen_sup=0.1):
        self.margen_inf = margen_inf 
        self.margen_sup = margen_sup
        self.min = 0.0
        self.max = 1.0
        self.activo = False

    def calibrar(self, min_val, max_val):
        if max_val <= min_val:
            return  # evita divisiones raras
        rango = max_val - min_val
        self.min = min_val + rango * self.margen_inf
        self.max = max_val - rango * self.margen_sup
        self.activo = True

    def procesar(self, x):
        if not self.activo:
            return x
        return np.clip((x - self.min) / (self.max - self.min), 0.0, 1.0)

class Registro_Max_Min:
    def __init__(self, nombre):
        self.nombre = nombre
        self.min = float("inf")
        self.max = float("-inf")
        self.change_max = False
        self.change_min = False

    def update(self,x):
        self.change_min = False
        self.change_max = False
        if x<self.min:
            self.min = x
            self.change_min = True
        if x>self.max:
            self.max = x
            self.change_max = True
            
    def imprime(self):
        print(f"{self.nombre}: [{self.max},\t {self.min}]")

    def reset(self):
        self.min = float("inf")
        self.max = float("-inf")
        self.change_max = False
        self.change_min = False