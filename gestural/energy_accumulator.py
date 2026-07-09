# gestural/energy_acummulators

import numpy as np 

class EnergyCapacitorC:
    def __init__(self, decay=0.95, gain=1.0, max_value=1.0):
        self.value = 0.0
        self.decay = decay        # 0.9–0.99 → más lento
        self.gain = gain
        self.max_value = max_value

    def update(self, energy_in):
        self.value *= self.decay
        self.value += self.gain * energy_in
        self.value = np.clip(self.value, 0, self.max_value)
        return self.value