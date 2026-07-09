import numpy as np 

class Kalman2D:
    def __init__(self, dt=0.1, sigma_a=1e-2, meas_noise=1e-2):
        # Estado [x, y, vx, vy]
        self.x = np.zeros((4,1))
        self.P = np.eye(4) * 1.0

        self.dt = dt 
        self.sigma_a = sigma_a
        
        self.F = np.array([[1,0,dt,0],
                           [0,1,0,dt],
                           [0,0,1,0],
                           [0,0,0,1]])

        self.Q = self._build_Q(self.dt,self.sigma_a)

        self.H = np.array([[1,0,0,0],
                           [0,1,0,0]])
        self.R = np.eye(2) * meas_noise

    def _build_Q(self, dt, sigma_a):
        q = sigma_a**2
        return np.array([
                [dt**4/4*q, 0,           dt**3/2*q, 0],
                [0,         dt**4/4*q,   0,         dt**3/2*q],
                [dt**3/2*q, 0,           dt**2*q,   0],
                [0,         dt**3/2*q,   0,         dt**2*q]
        ])

    def set_sigma_a(self, sigma_a):
        self.sigma_a = sigma_a
        self.Q = self._build_Q(self.dt, sigma_a)

    def update(self, z):
        # Predicción
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        
        # Actualización
        y = z.reshape(2,1) - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x += K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P
        
        return self.x[0,0], self.x[1,0]

    def velocity(self):
        # Devuelve velocidad filtrada
        return self.x[2,0], self.x[3,0]