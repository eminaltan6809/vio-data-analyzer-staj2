# pj-script: python
"""
PlotJuggler 4 Transform Editor Script: 3D Vector Magnitude ||v||_2 = sqrt(x^2 + y^2 + z^2).
Bind v1=ax, v2=ay, v3=az (or gx, gy, gz) in PlotJuggler 4 Transform Editor.
"""

import math


class VIOVectorNorm3D:
    id = "vio_vector_norm_3d"
    name = "VIO 3D Vector Norm"
    output = "double"

    @staticmethod
    def create(params):
        return VIOVectorNorm3D()

    def calculate(self, time, value, *args):
        y = args[0] if len(args) > 0 else 0.0
        z = args[1] if len(args) > 1 else 0.0
        return math.sqrt(value * value + y * y + z * z)
