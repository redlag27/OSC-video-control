# osc/osc_module.py
from osc.wrapper import OSCClientWrapper
from typing import List, Dict

class OSCManager:
    """
    Encapsula la creación del cliente OSC, registro de señales y envío de valores.
    """
    def __init__(self, ip="127.0.0.1", port=8000):
        self.ip = ip
        self.port = port
        self.cliente = OSCClientWrapper(ip=self.ip, port=self.port)
        self.registered_signals = []

    def register_signals(self, quadrants_signals: List[Dict[str, "Signal"]]):
        """
        Registra todas las señales de cada cuadrante con una ruta /q{n}/{signal_name}.
        """
        self.registered_signals = []
        for i, quad in enumerate(quadrants_signals, start=1):
            for name, signal in quad.items():
                ruta = f"/q{i}/{name}"
                self.cliente.register_signal(signal.name, ruta)
                self.registered_signals.append((signal.name, ruta))

    def send_all(self, quadrants_signals: List[Dict[str, "Signal"]], timestamp=None):
        """
        Envía todos los valores actuales de las señales al cliente OSC.
        """
        for quad in quadrants_signals:
            for signal in quad.values():
                self.cliente.send(signal.name, signal.norm)

    def configurar(self, ip=None, port=None):
        """
        Cambia la configuración del cliente OSC.
        """
        if ip is not None:
            self.ip = ip
        if port is not None:
            self.port = port

        self.cliente = OSCClientWrapper(ip=self.ip, port=self.port)

        # re-registrar señales existentes
        for name, ruta in self.registered_signals:
            self.cliente.register_signal(name, ruta)

    def info(self):
        print(f"OSC configurado en {self.ip}:{self.port}")
        print("Señales registradas:")
        for name, ruta in self.registered_signals:
            print(f"\t{name} -> {ruta}")