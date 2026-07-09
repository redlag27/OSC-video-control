import numpy as np 

class GesturalMass:
    def __init__(self, center=0.5, mass=10.0, visc=2.0, k_pos=3.0, k_energy=1.0):
        self.center = center
        self.pos_x = center
        self.pos_y = center
        self.vel_x = 0.0
        self.vel_y = 0.0
        self.mass = mass

        self.visc = visc
        self.k_pos = k_pos
        self.k_energy = k_energy

    def update(self, cx, cy, energy):
        # EJE X
        error_x = cx - self.pos_x

        F_pos_x = self.k_pos * error_x
        F_energy_x = self.k_energy * energy * error_x

        F_x = F_pos_x + F_energy_x
        F_x -= self.visc * self.vel_x

        a_x = F_x / self.mass
        self.vel_x += a_x
        self.pos_x += self.vel_x
        if self.pos_x <= 0.0 or self.pos_x >= 1.0:
            self.vel_x *= -0.025
        self.pos_x = np.clip(self.pos_x, 0.0, 1.0)

        # EJE Y
        error_y = cy - self.pos_y

        F_pos_y = self.k_pos * error_y
        F_energy_y = self.k_energy * energy * error_y

        F_y = F_pos_y + F_energy_y
        F_y -= self.visc * self.vel_y

        a_y = F_y / self.mass
        self.vel_y += a_y

        if self.pos_y <= 0.0 or self.pos_y >= 1.0:
            self.vel_y *= -0.025
        self.pos_y += self.vel_y
        self.pos_y = np.clip(self.pos_y, 0.0, 1.0)

        return self.pos_x, self.pos_y

class GesturalJitter:
    def __init__(self, alpha=0.98, depth=0.1, decay=0.67):
        self.alpha = alpha
        self.pos_x = 0.5
        self.pos_y = 0.5
        self.jitter_x = 0.0
        self.jitter_y = 0.0
        self.depth = depth
        self.decay = decay

    def update(self, x_k, y_k, energy):
        # --- Filtro LP sobre la posición ---
        self.pos_x = self.alpha * x_k + (1 - self.alpha) * self.pos_x
        self.pos_y = self.alpha * y_k + (1 - self.alpha) * self.pos_y

        # --- Jitter dependiente de energía ---
        jitter_strength = energy * self.depth  # escala base del jitter
        self.jitter_x += (np.random.rand() - 0.5) * jitter_strength
        self.jitter_y += (np.random.rand() - 0.5) * jitter_strength

        # --- Decay del jitter ---
        self.jitter_x *= self.decay
        self.jitter_y *= self.decay

        # --- Posición final ---
        out_x = self.pos_x + self.jitter_x
        out_y = self.pos_y + self.jitter_y

        return out_x, out_y

class GesturalMassAcc:
    def __init__(self, center=0.5, mass=5.0, e_gain=130.0, friction=0.98):
        self.center = center
        self.pos_x = center
        self.pos_y = center
        self.vel_x = 0.0
        self.vel_y = 0.0
        self.mass = mass
        self.e_gain = e_gain
        self.friction = friction
        
    def update(self, ax_ext, ay_ext, energy_spike):
        gain = self.e_gain * energy_spike

        self.vel_x += gain * ax_ext
        self.vel_y += gain * ay_ext

        self.vel_x *= self.friction
        self.vel_y *= self.friction

        if self.pos_x <= 0.0 or self.pos_x >= 1.0:
            self.vel_x *= -0.35
        if self.pos_y <= 0.0 or self.pos_y >= 1.0:
            self.vel_y *= -0.35

        self.pos_x += self.vel_x
        self.pos_y += self.vel_y

        # --- Limitar a [0,1] ---
        self.pos_x = np.clip(self.pos_x, 0.0, 1.0)
        self.pos_y = np.clip(self.pos_y, 0.0, 1.0)

        return self.pos_x, self.pos_y

class Resorte:
    def __init__(self, centro=0.5, mass=10.0, visc=2.0, k_energy=1.0, k_retorno=0.5):
        self.centro = centro
        self.pos_x = centro
        self.pos_y = centro
        self.vel_x = 0.0
        self.vel_y = 0.0
        self.mass = mass

        self.visc = visc
        self.k_energy = k_energy
        self.k_retorno = k_retorno
        
    def update(self, cx, cy, energy):
        # EJE X
        tension_x = (cx - self.pos_x) * 2
        alejamiento_x = (self.centro-self.pos_x) * 2

        F_estiramiento_x = self.k_energy * energy * tension_x
        F_retorno_x = self.k_retorno * alejamiento_x

        F_x = F_estiramiento_x + F_retorno_x
        F_x -= self.visc * self.vel_x

        a_x = F_x / self.mass
        self.vel_x += a_x
        
        if self.pos_x <= 0.0 or self.pos_x >= 1.0:
            self.vel_x *= -0.025

        self.pos_x += self.vel_x
        self.pos_x = np.clip(self.pos_x, 0.0, 1.0)

        # EJE Y
        tension_y = (cy - self.pos_y) * 2
        gravedad_y = (self.centro-self.pos_y) * 2

        F_estiramiento_y = self.k_energy * tension_y
        F_retorno_y = self.k_retorno * gravedad_y

        F_y = F_estiramiento_y + F_retorno_y
        F_y -= self.visc * self.vel_y

        a_y = F_y / self.mass
        self.vel_y += a_y

        if self.pos_y <= 0.0 or self.pos_y >= 1.0:
            self.vel_y *= -0.025

        self.pos_y += self.vel_y
        self.pos_y = np.clip(self.pos_y, 0.0, 1.0)

        distancia_alejada_x = abs(self.pos_x - self.centro)
        distancia_alejada_y = abs(self.pos_y - self.centro)

        return self.pos_x, self.pos_y, distancia_alejada_x, distancia_alejada_y

class Seguidor1D:
    def __init__(self, mass=1.0, visc=1.0, k_energy=1.0, influencia=0.5):
        self.pos = 0.0
        self.vel = 0.0
        self.mass = mass
        self.visc = visc
        self.influencia = influencia
        self.k_energy = k_energy

    def update(self, cy, energy):
        target = self.influencia * cy + self.k_energy * energy
        
        F = target - self.pos
        F -= self.visc * self.vel
        a = F / self.mass

        self.vel += a
        self.pos += self.vel

        self.pos = np.clip(self.pos, 0.0, 1.0)
        
        return self.pos