import cv2
import numpy as np
from vision.kalman_2D import Kalman2D
from dataclasses import dataclass

VENTANA_CALIBRACION = 50
eps = 1e-6
k_dim = 2

def crear_kernel_gaussiano(sigma, size=None):
    if size is None:
        size = int(6*sigma +1)
    if size % 2 == 0:
        size +=1

    ax = np.arange(-size//2 + 1, size//2 +1)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx**2+yy**2)/(2*sigma**2))
    kernel /= np.sum(kernel)

    return kernel

@dataclass
class CentroMasaResult:
    cx:float
    cy:float
    vx:float
    vy:float
    ax:float
    ay:float
    energy:float
    delta_energy:float
    motion_amount:float
    delta_motion_amount:float
    fragmentation:float
    v_abs:float

class CentroMasa:
    def __init__(self, centro=0.5, mirror_x=True, mirror_y=True, 
                kP_min=0.998, kP_max=6.015, kR_min=0.56, kR_max=0.6633, 
                alpha_P=0.89, alpha_R=0.67, alpha_acc=0.7,
                snr_ref=0.708, v_scale = 0.0573,  v0 = 0.0066,
                k_noise=3.2, sigma_blur=10, beta=0.596, config_kalman=None
                ):

        # PARÁMETROS GENERALES
        self.centro = centro                   # Valor normalizado, 0.5 en X e Y representa el centro de la imagen
        self.mirror_x = mirror_x               # Espejar X: si es True voltea la imagen en eje X
        self.mirror_y = mirror_y               # Expejar Y: si es True voltea la imagen en eje Y
        
        # FILTRO KALMAN
        self.kf = Kalman2D(1e-2, 1e-2)      # Recibe la instancia del Objeto Kalman2D
        self.config_kalman = config_kalman
        self.kf.x[0,0] = self.centro
        self.kf.x[1,0] = self.centro

            # Process noise, sigma a: incertidumbre en la predicción
        self.kP_min = kP_min                 # Factor mínimo respecto desviación del ruido: el filtro pondera más la predicción
        self.kP_max = kP_max                # Factor máximo respecto desviación del ruido: el filtro pondera menos la predicción
        self.alpha_P = alpha_P               # Factor que suaviza los cambios en P
        self.P_min = 1e-1
        self.P_max = 2.0
        self.P_eff = None                  # Valor actualizado del Process noise (P) que se adapta suavemente entre kP_min*desv y kP_max*desv
            
            # Measure noise, R:  incertidumbre de la medición
        self.kR_min = kR_min                # factor mínimo respecto desviación del ruido: el filtro espera poco ruido y confía más en la medición
        self.kR_max = kR_max                  # factor máximo respecto desviación del ruido: el filtro espera más ruido y confía menos en la medición
        self.alpha_R = alpha_R                # factor que suaviza los cambios en R
        self.R_min = 1e-3
        self.R_max = 1.0
        self.R_eff = None                  # Valor actualizado del Measure noise (R) que se adapta suavemente entre kR_min*desv y kR_max*desv

        # CALIBRACIÓN
        self.calibrando_ruido = False      # Flag para iniciar o finalizar la calibración
        self.noise_frames = []             # Array que almacena los valores de mediana de cada frame
        self.sigma_noise_frames = []       # Array que almacena la mediana de las diferencias entre el frame completo y el valor mediana (centro del ruido)
        self.p95_frames = []               # Percentil 95 de la distribución del ruido, para estimar ruido máximo
        self.noise_base = 0.0
        self.sigma_noise = 1.0
        self.noise_ref = 1.0
        self.k_noise = k_noise                # Factor que establece un límite superior para el ruido a partir de su desviación típica
        
        # OTROS AJUSTES
        self.v0 = v0
        self.v_scale = v_scale
        self.sigma_blur = sigma_blur               # Valor de desviación en píxeles para crear la masa de desenfoque gausiana  
        self.snr_ref = snr_ref                 # Valor referencia para normalizar snr [0,1] a partir de función logarítmica. Atiende al snr en bruto (energía)
        self.beta = beta                    # Para que no sature la hipérbola del cálculo de posición ante picos de energía SNR alto
        self.kernel_gauss = crear_kernel_gaussiano(self.sigma_blur)
        self.kernel_morph = np.ones((k_dim, k_dim), np.uint8)
        self._snr_n_prev = 1.0
        self._scale_eff = 1.0
        
        # CINEMÁTICA Y DINÁMICA
        self.vx_prev = 0.0                 # Velocidad en frame anterior en eje X
        self.vy_prev = 0.0                 # Velocidad en frame anterior en eje Y
        self.ax = 0.0                      # Aceleración en eje X
        self.ay = 0.0                      # Aceleración en eje Y
        self.alpha_acc = alpha_acc               # Coeficiente de suavizado de la aceleración 0 lento, 1 instantánea
        self.energy_prev = 0.0
        self.delta_energy = 0.0
        self.fragmentation_prev = 0.0
        self.alpha_frag = 0.2
    
    def _ensure_grid(self, diff):
        """ Precalcula el grid sólo si cambia la resolución """
        shape = diff.shape
        if not hasattr(self, "_grid_shape") or self._grid_shape != shape:
            h, w = shape
            self._grid_shape = shape
            self._h = h  
            self._w = w
            self._ys, self._xs = np.mgrid[0:h, 0:w]
            self._xs_norm = self._xs/(w-1)     
            self._ys_norm = self._ys/(h-1)

    def iniciar_calibracion_ruido(self):
        """ Activa flag e inicializa las listas de frames"""
        self.calibrando_ruido = True        
        self.noise_frames = []
        self.sigma_noise_frames =[]
        self.p95_frames = []
    
    def _calibrar_frame(self, noise, sigma, noise_ref):
        """ Recibe datos de medición estadística directa y los añade
                a los arrays de calibración """
        self._append_frame(self.noise_frames, noise)
        self._append_frame(self.sigma_noise_frames, sigma)
        self._append_frame(self.p95_frames, noise_ref)

    def finalizar_calibracion_ruido(self):
        """ Finaliza los cálculos del ruido calibrado, desviación 
                y referencia tope de ruido """
        if len(self.noise_frames) == 0:
            print("No hay datos de ruido acumulados. Calibración cancelada.")
            return

        self.calibrando_ruido = False                                               # Desactiva el flag y realiza los cálculos finales de calibración
        self.noise_base = float(np.median(self.noise_frames))                       # Ruido como mediana
        self.sigma_noise = float(max(np.median(self.sigma_noise_frames), 100*eps))  # Sigma como mediana de las diferencias respecto al ruido                                      
        p95_base = float(np.median(self.p95_frames))                                # Por debajo queda el 95% de la distribución del ruido, casi el máximo estadístico
        noise_guard = self.noise_base + self.k_noise * self.sigma_noise             # Factor k: ¿cuántas veces la desviación se puede seguir considerando ruido como máximo?                                 
        self.noise_ref = max(min(p95_base, noise_guard), self.noise_base + eps)     # Referencia del techo de ruido, el que menos se aleje, evitar division por 0
        self.P_min = self.kP_min * self.sigma_noise                                 # Confiabilidad mínima en la medición sobre la predicción
        self.P_max = self.kP_max * self.sigma_noise                                 # Confiabilidad máxima en la medición sobre la predicción
        self.R_min = (self.kR_min * self.sigma_noise)**2                                # Ruido mínimo esperado en medición
        self.R_max = (self.kR_max * self.sigma_noise)**2                                 # Ruido máximo esperado en medición

        print(  
                "CALIBRACIÓN COMPLETADA\nNiveles de ruido:\n"
                f"\t·Centro: {self.noise_base}\n"
                f"\t·Sigma: {self.sigma_noise}\n"
                f"\t·Cola superior: {self.noise_ref}\n"
                f"Rangos del filtro Kalman:\n"
                f"\t·R mínima: {self.R_min}\n"
                f"\t·R máxima: {self.R_max}\n"
                f"\t·P mínima: {self.P_min}\n"
                f"\t·P máxima: {self.P_max}\n"
        )

    def _calcular_snr_pesos(self,diff):
        """ Calcula la energía, la relación señal-ruido (SNR) y los pesos
            a partir del array 2D diff """

        energy = np.mean(diff)

        inv_noise = 1.0/(self.noise_ref - self.noise_base + eps)
        snr = energy * inv_noise - self.noise_base * inv_noise
        snr = max(snr, 0.0)
        snr_n = 1-np.exp(-snr/self.snr_ref)

        inv_sigma = 1.0 / (self.sigma_noise + eps)
        z = diff * inv_sigma - self.noise_base * inv_sigma
        np.maximum(z,0, out=z)

        z_max = (self.noise_ref - self.noise_base) * inv_sigma
        z_max_eff = max(z_max, eps) * (1 + 0.8 * snr_n)

        weight =  z / (1.0 + (z / z_max_eff)**self.beta)
        weight = cv2.filter2D(weight, cv2.CV_32F, self.kernel_gauss)

        delta_energy = energy-self.energy_prev
        delta_energy = np.clip(delta_energy, 0, None)
        self.energy_prev = energy
        self._snr_n_prev = snr_n

        return snr_n, weight, energy, delta_energy, z_max_eff

    def _actualizar_kalman(self, cx_raw, cy_raw, snr_n):
        """ Ajusta parámetros del filtro Kalman dependientes del SNR y 
            la velocidad estimada """

        cfg = self.config_kalman

        v = np.hypot(self.vx_prev,self.vy_prev)

        sigmoid_v = 1/(1+np.exp(-(v-self.v0)/self.v_scale))
        P_target = cfg["kP_min"]*self.sigma_noise + sigmoid_v * (cfg["kP_max"] - cfg["kP_min"])*self.sigma_noise
        
        R_target = (cfg["kR_min"]*self.sigma_noise)**2 * snr_n + (1-snr_n) * (cfg["kR_max"] * self.sigma_noise)**2
        
        if self.P_eff is None:
            self.P_eff = P_target

        if self.R_eff is None:
            self.R_eff = R_target

        self.P_eff = (1 - self.alpha_P) * self.P_eff + self.alpha_P * P_target
        self.R_eff = (1 - self.alpha_R) * self.R_eff + self.alpha_R * R_target

        self.kf.set_sigma_a(self.P_eff)
        self.kf.R = np.eye(2) * self.R_eff
        
        cx, cy = self.kf.update(np.array([cx_raw, cy_raw]))
        vx, vy = self.kf.velocity()

        return cx, cy, vx, vy

    def _medir_ruido_frame(self,diff):
        """ Cálculo estadístico instantáneo del nivel del ruido y su desviación """
        noise = np.median(diff)
        sigma_noise = 1.4826 * np.median(np.abs(diff - noise))
        noise_ref = np.percentile(diff, 95)

        return noise, sigma_noise, noise_ref

    def _append_frame(self, lst, value):
        """ Mantiene un buffer limitado agregando un valor y descartando el más antiguo """
        lst.append(value)
        if len(lst) > VENTANA_CALIBRACION:
            lst.pop(0)

    def _calcular_motion_amount(self, diff):
        """ Calcula la cantidad de movimiento """
        umbral = self.noise_base + 2.0 * self.sigma_noise
        motion_mask = (diff > umbral).astype(np.uint8)
        motion_mask = cv2.morphologyEx(motion_mask, cv2.MORPH_OPEN, self.kernel_morph)

        return cv2.countNonZero(motion_mask), motion_mask

    def _calcular_aceleracion(self,vx,vy,dt):
        """ Calcula la aceleración y aplica un factor 
                de suavizado exponencial """
        ax_inst = (vx - self.vx_prev)/max(dt,eps)
        ay_inst = (vy - self.vy_prev)/max(dt,eps)
        self.ax = (1 - self.alpha_acc) * self.ax + self.alpha_acc * ax_inst
        self.ay = (1 - self.alpha_acc) * self.ay + self.alpha_acc * ay_inst
        self.vx_prev = vx
        self.vy_prev = vy

    def _calcular_fragmentacion(self, motion_mask, motion_amount):
        """ Calcula la fragmentación a partir del número de blobs relativos al motion amount """

        if motion_amount <= 0:
            return 0.0

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(motion_mask)

        min_area = 4  # ajustable según resolución
        num_blobs = 0

        for i in range(1, num_labels):  # 0 es fondo
            if stats[i, cv2.CC_STAT_AREA] > min_area:
                num_blobs += 1

        fragmentation_raw = num_blobs / (motion_amount + eps)

        # Suavizado exponencial
        fragmentation = (
            (1 - self.alpha_frag) * self.fragmentation_prev +
            self.alpha_frag * fragmentation_raw
        )

        self.fragmentation_prev = fragmentation

        return fragmentation

    def update(self, diff, dt):
        """ diff debe ser un array tipo np.float32"""    
        snr_decision = self._snr_n_prev

        if snr_decision < 0.1:
            scale_target = 0.25
        elif snr_decision < 0.3:
            scale_target = 0.5
        else:
            scale_target = 1.0

        self._scale_eff = 0.9 * self._scale_eff + 0.1 * scale_target
        scale = self._scale_eff

        if scale < 0.9999:
            diff_ds = cv2.resize(diff, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        else:
            diff_ds = diff
        self._ensure_grid(diff_ds)
        noise, sigma, noise_ref = self._medir_ruido_frame(diff_ds)
        if self.calibrando_ruido:
            self._calibrar_frame(noise, sigma, noise_ref)

        motion_amount, motion_mask = self._calcular_motion_amount(diff_ds)
        delta_motion_amount = motion_amount - getattr(self,'motion_amount_prev',0)
        delta_motion_amount = np.clip(delta_motion_amount, 0, None)
        self.motion_amount_prev = motion_amount

        fragmentation = self._calcular_fragmentacion(motion_mask, motion_amount)

        snr_n, weight, energy, delta_energy, z_max_eff = self._calcular_snr_pesos(diff_ds)
        total = np.sum(weight, dtype=np.float64)

        cx_raw, cy_raw = (self.centro, self.centro) if total <=0 else (  np.sum( self._xs_norm*weight,dtype=np.float64 )/total,  np.sum( self._ys_norm*weight,dtype=np.float64 )/total  )

        cx, cy, vx, vy = self._actualizar_kalman(cx_raw, cy_raw, snr_n)
        self._calcular_aceleracion(vx,vy,dt)
        v_abs = np.hypot(vx,vy)

        cx, vx, self.ax = (1.0 - cx, -vx, -self.ax) if self.mirror_x else (cx, vx, self.ax)
        cy, vy, self.ay = (1.0 - cy, -vy, -self.ay) if self.mirror_y else (cy, vy, self.ay)

        return CentroMasaResult(
            cx=cx,                       cy=cy,
            vx=vx,                       vy=vy,
            ax=self.ax,                  ay=self.ay,
            energy=energy,               delta_energy=delta_energy,
            motion_amount=motion_amount, delta_motion_amount=delta_motion_amount,
            fragmentation=fragmentation, v_abs=v_abs
        )