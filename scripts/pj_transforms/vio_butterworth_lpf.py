# pj-script: python
"""
PlotJuggler 4 Transform Editor Script: 2nd-Order Causal Butterworth Low-Pass Filter.
Configured for fs = 200 Hz, fc = 6 Hz. Paste into PlotJuggler 4 Transform Editor.
"""


class VIOButterworthLPF:
    id = "vio_butterworth_lpf_6hz"
    name = "VIO Butterworth LPF (fc=6Hz, fs=200Hz)"
    output = "double"

    def __init__(self):
        self.b0 = 0.007820208033497172
        self.b1 = 0.015640416066994344
        self.b2 = 0.007820208033497172
        self.a1 = -1.734725768809275
        self.a2 = 0.7660066009432638
        self.x1 = None
        self.x2 = 0.0
        self.y1 = 0.0
        self.y2 = 0.0

    @staticmethod
    def create(params):
        return VIOButterworthLPF()

    def calculate(self, time, value, *args):
        if self.x1 is None:
            self.x1 = value
            self.x2 = value
            self.y1 = value
            self.y2 = value
            return value
        y = (
            self.b0 * value
            + self.b1 * self.x1
            + self.b2 * self.x2
            - self.a1 * self.y1
            - self.a2 * self.y2
        )
        self.x2 = self.x1
        self.x1 = value
        self.y2 = self.y1
        self.y1 = y
        return y
