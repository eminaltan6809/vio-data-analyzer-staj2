# pj-script: python
"""
PlotJuggler 4 Transform Editor Script: Causal Moving Average Filter (window = 11).
"""


class VIOMovingAverage:
    id = "vio_moving_average_11"
    name = "VIO Causal Moving Average (w=11)"
    output = "double"

    def __init__(self, window=11):
        self.window = window
        self.buf = []
        self.running_sum = 0.0

    @staticmethod
    def create(params):
        return VIOMovingAverage(window=11)

    def calculate(self, time, value, *args):
        self.buf.append(value)
        self.running_sum += value
        if len(self.buf) > self.window:
            self.running_sum -= self.buf.pop(0)
        return self.running_sum / len(self.buf)
