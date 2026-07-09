# gestural/filters.py

class OnePoleLP:
    def __init__(self, alpha):
        self.y = 0.5
        self.alpha = alpha

    def update(self, x):
        self.y += self.alpha * (x - self.y)
        return self.y

class OnePoleLP_2D:
    def __init__(self, alpha):
        self.x = 0.5
        self.y = 0.5
        self.alpha = alpha

    def update(self, x, y):
        self.x += self.alpha * (x - self.x)
        self.y += self.alpha * (y - self.y)
        return self.x, self.y