import sys
import os
import casadi as ca
from utils import *
from centralized import CentralizedProb
import numpy as np
import pinocchio as pin
from scipy.signal import cont2discrete
# import pinocchio.casadi as cpin
# print(dir(cpin)) -> prints callable functions

class dyn_admm(CentralizedProb):
    def __init__(self, H, dt, m, v_list, fmin):
        super().__init__(self, H, dt, m, v_list, fmin):
            pass

    def update_xk(self, x):
        pass

    def update_yk(self, y):
        pass


