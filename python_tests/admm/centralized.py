import sys
import os
import casadi as ca
from utils import *
import numpy as np
import pinocchio as pin
from scipy.signal import cont2discrete
# import pinocchio.casadi as cpin
# print(dir(cpin)) -> prints callable functions


class CentralizedProb:
    def __init__(self, H, dt, m, v_list, fmin):
        self.H = H
        self.fmin = fmin
        self.nx_mass = 2 
        self.nu_mass = 4
        self.nx_actuator = 2
        self.nu_actuator = 1

        self.v1 = v_list[0]
        self.v2 = v_list[1]
        K = [self.v1[0], self.v2[0]]
        B = [self.v1[1], self.v2[1]]

        A1, B1 = actuator_ss()
        A2, B2 = actuator_ss()
        Am, Bm = object_ss(m, B, K)

        # Continous State Space
        zrs2 = np.zeros((self.nx_actuator, self.nx_actuator))
        zrs = np.zeros((2, 1))
        A_ = np.block([[A1, zrs2, zrs2], [zrs2, A2, zrs2], [Bm, Am]])
        B_ = np.block([[B1, zrs], [zrs, B2], [np.zeros((2, 2))]])
        C_ = np.zeros(3 * self.nx_actuator + self.nx_mass); C_[-2] = 1
        D_ = np.zeros((2 * self.nu_actuator, 3 * self.nx_actuator + self.nx_mass))
        (A_d, B_d, C_d, _, _) = cont2discrete((A_, B_, C_, D_), dt)
        S1 = np.block([np.eye(2), zrs2, -np.eye(2)])
        S2 = np.block([zrs2, np.eye(2), -np.eye(2)])
        S =  np.vstack([S1, S2])
        V = np.block([[np.zeros((1, 2)), self.v1.T], [np.zeros((1, 2)), self.v2.T]])
        self.G = V @ S # Selection matrix, G @ x calculates stack of (x1 - xm) (x2 - xm)
        self.A_ = A_d
        self.B_ = B_d
        self.C_ = C_d
        # Solver Initialization
        self.solverOptions = {
                'print_time': 0,
                'expand': True,
                'ipopt.print_level': 0,
                }
        self.opti_f, self.x0, self.X, self.U = self.create_ocp_f(A_d, B_d)
        # self.optimizer, self.var_dict, self.x0 = self.create_ocp()

    def create_ocp_f(self, A, B):
        H = self.H
        opti = ca.Opti()

        X = []
        U = []

        nx = 2 * self.nx_actuator + self.nx_mass
        nu = 2 * self.nu_actuator
        x0 = opti.parameter(nx)
        for k in range(H):
            X.append(opti.variable(nx))
            U.append(opti.variable(nu))

        X.append(opti.variable(nx))

        # Cost function
        obj = 0
        for k in range(H):
            obj += 5 * X[k].T @ X[k]
            obj += U[k].T @ U[k]

        obj += 50 * X[H].T @ X[H]
        opti.minimize(obj)

        # Subject to the model/ discrete function
        opti.subject_to(X[0] == x0)

        f_min_cas = ca.DM(np.array([self.fmin, self.fmin]))
        for k in range(H):
            opti.subject_to(X[k + 1] == ca.DM(A) @ X[k] + ca.DM(B) @ U[k])
            # opti.subject_to(ca.norm_1(self.G @ X[k]) >= f_min_cas)

        opti.solver('ipopt', self.solverOptions)
        return opti, x0, X, U

    def steady_state_x(self, rsp):
        nx = 2 * self.nx_actuator + self.nx_mass
        nu = 2 * self.nu_actuator
        ny = 1
        # Steady state matrices
        C_ = np.zeros((1, nx + nu))
        C_[0, -(nu + self.nx_mass)] = 1
        A_ss = np.block([[self.A_ - np.eye(nx), self.B_], [C_]])
        b_ss = np.zeros((nx + ny))
        b_ss[-1] = rsp
        # Casadi
        opti = ca.Opti()
        x = opti.variable(nx + nu)
        A_cas = ca.DM(A_ss)
        b_cas = ca.DM(b_ss)
        r = A_cas @ x - b_cas
        opti.minimize(ca.sumsqr(r))
        f_min_cas = ca.DM(np.array([self.fmin, -self.fmin]))
        opti.subject_to(ca.DM(self.G) @ x[:nx] >= f_min_cas)
        opti.solver('ipopt', self.solverOptions)
        sol = opti.solve()
        return sol.value(x[:nx]), sol.value(x[-nu:])
    
    def solve_f(self, initial_x):
        self.opti_f.set_value(self.x0,  initial_x)
        sol = self.opti_f.solve()
        return sol.value(self.U[0])
    
    def system_step(self, x0, u) -> np.ndarray:
        return self.A_ @ x0 + self.B_ @ u
