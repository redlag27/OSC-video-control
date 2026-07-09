# teclado/keyboard.py

import msvcrt

class KeyboardHandler:
	def __init__(self):
		self.key_map ={}
		self.quit = False

	def register(self, key, func):
		self.key_map[key.lower()] = func

	def check(self):
		if msvcrt.kbhit():
			key = msvcrt.getch().decode('utf-8').lower()
			if key in self.key_map:
				return self.key_map[key]()
			if key == 'q':
				self.quit = True

		return None