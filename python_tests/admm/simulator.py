import sys
import os
import casadi as ca
from utils import *
from centralized import CentralizedProb
import numpy as np
# import pinocchio.casadi as cpin
# print(dir(cpin)) -> prints callable functions


def main():
    m = 1
    dt = 0.05
    H = 50
    v1 = np.array([.5, 1])
    v2 = np.array([-.5, -1])
    fmin = 1

    # Adisc, Bdisc = zohObjectDynamics(m, B, K, dt)
    # print(f'Discrete Matrices {Adisc} and {Bdisc}')
    prob1 = CentralizedProb(H, dt, m, [v1, v2], fmin)

    x0, u0 = prob1.steady_state_x(5)
    print(x0, u0)
    xf, uf = prob1.steady_state_x(1)

    T = 20
    N = int(T/dt)
    t = np.linspace(0, T, N+1)
    x = x0
    # e = x0 - xf
    for i in range(N):
        u = prob1.solve_f(x - xf)
        # du = prob1.solve_f(e)
        x_next = prob1.system_step(x, u + uf)
        # e = prob1.system_step(e, du)
        x = x_next

    print(f'Final x {x}, desired x {xf}, with u {uf}')
    print(prob1.G @ xf)


if __name__ == "__main__":
    main()
