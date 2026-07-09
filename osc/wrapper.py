# osc/wrapper.py

from pythonosc import udp_client

class OSCClientWrapper:
	def __init__(self, ip, port):
		self.client = udp_client.SimpleUDPClient(ip, port)
		self.signals = {}

	def register_signal(self, name, path):
		self.signals[name] = path

	def send(self, name, value):
		if name not in self.signals:
			raise ValueError(f"Señal '{name}' no registrada en OSC")

		path = self.signals[name]
		
		self.client.send_message(path, value)
			
	def send_signal(self, signal, now=None):
		if signal.name not in self.signals:
			return

		if not signal.ready_to_send(now):
			return

		self.send(signal.name, signal.norm)
		signal.mark_sent(now)

	def send_all(self, signals, now=None):
		for s in signals.values():
			self.send_signal(s, now)

	def config_osc(self, ip, port):
		self.client = udp_client.SimpleUDPClient(ip, port)