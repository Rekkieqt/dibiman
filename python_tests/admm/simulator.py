import sys
import os
import casadi as ca
from utils import *
from centralized import CentralizedProb
from admm import ADMMProb
from test import TestProb
import numpy as np


def main():
    m = 1
    dt = 0.05
    H = 2
    v1 = np.array([.5, 1])
    v2 = np.array([-.5, -1])
    fmin = [.5, -.5]

    # Adisc, Bdisc = zohObjectDynamics(m, B, K, dt)
    # print(f'Discrete Matrices {Adisc} and {Bdisc}')
    prob1 = CentralizedProb(H, dt, m, [v1, v2], fmin)
    prob2 = ADMMProb(H, dt, m, [v1, v2], fmin, []); prob2.create_admm_ocp()
    prob_t = TestProb(H, dt, m, [v1, v2], fmin, [])

    x0, u0 = prob1.steady_state_x(5)
    xf, uf = prob1.steady_state_x(1)
    print(f'Initial x {x0}\n')

    # prob2.admm_solve(x0 - xf)
    T = .50
    N = int(T/dt)
    t = np.linspace(0, T, N+1)
    x = x0
    for i in range(N):
        # u = prob1.solve_f(x - xf)
        u = prob2.admm_solve_f(x - xf)
        # u = prob_t.solve_f(x - xf)
        # print(u)
        x_next = prob1.system_step(x, u + uf)
        x = x_next

    print(f'Final x {x}\n desired x {xf}')


if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True)
    main()
