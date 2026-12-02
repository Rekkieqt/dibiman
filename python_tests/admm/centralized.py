import sys
import casadi as ca
from utils import *
import numpy as np
from scipy.signal import cont2discrete
from scipy.linalg import block_diag


class CentralizedProb:
    def __init__(self, H, dt, m, act_list, fmin):
        self.H = H
        self.fmin = fmin
        self.nx_mass = 2 
        self.nu_mass = 4
        self.nx_actuator = 2
        self.nu_actuator = 1
        self.n_nodes = len(act_list)
        n_nodes = self.n_nodes
        nx_act = self.nx_actuator
        nu_act = self.nu_actuator
        nx_mass = self.nx_mass

        self.v1 = act_list[0]
        self.v2 = act_list[1]
        K, B = map(list, zip(*act_list))
        print(K, B)

        A1, B1 = actuator_ss()
        A2, B2 = actuator_ss()
        Am, Bm = object_ss(m, B, K)

        B_list = [B for _, B in (actuator_ss() for _ in range(n_nodes))]   
        print(block_diag(B_list))
        # Continous State Space
        zrs2 = np.zeros((nx_act, nx_act))
        zrs = np.zeros((nx_act, nu_act))
        A_ = np.block([[A1, zrs2, zrs2], [zrs2, A2, zrs2], [Bm, Am]])
        B_ = np.block([[B1, zrs],[ zrs, B2], [np.zeros((nx_mass, nx_mass))]])

        C_ = np.zeros(n_nodes * nx_act + nx_mass); C_[-2] = 1
        D_ = np.zeros((n_nodes * nu_act, n_nodes * nx_act + nx_mass))
        (A_d, B_d, C_d, _, _) = cont2discrete((A_, B_, C_, D_), dt)

        S = block_diag(*(np.eye(nx_act) for _ in range(n_nodes)))
        S = np.block([S, np.vstack([-np.eye(nx_act)] * n_nodes)])

        V = np.block([[np.zeros((1, 2)), self.v1.T], [np.zeros((1, 2)), self.v2.T]])
        # V = block_diag(*act_list)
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
        self.opti_f, self.x0, self.X, self.U = self.create_ocp(A_d, B_d)
        # self.optimizer, self.var_dict, self.x0 = self.create_ocp()

    def create_ocp(self, A, B):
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

        f_min_cas = ca.DM(np.array(self.fmin))
        for k in range(H):
            opti.subject_to(X[k + 1] == ca.DM(A) @ X[k] + ca.DM(B) @ U[k])
            # opti.subject_to(ca.norm_1(self.G @ X[k]) >= f_min_cas)

        opti.solver('ipopt', self.solverOptions)
        return opti, x0, X, U

    def steady_state_x(self, rsp):
        nx = self.n_nodes * self.nx_actuator + self.nx_mass
        nu = self.n_nodes * self.nu_actuator
        ny = 1
        # Steady state matrices
        # Casadi
        opti = ca.Opti()
        x = opti.variable(nx + nu)
        A_cas = ca.DM(np.block([[self.A_ - np.eye(nx), self.B_], 
                                [self.C_, np.zeros((ny, nu))]]))
        b_cas = ca.DM.zeros((nx + ny))
        b_cas[-1] = rsp

        opti.minimize(ca.sumsqr(A_cas @ x - b_cas))
        opti.subject_to(ca.DM(self.G) @ x[:nx] >= ca.DM(np.array(self.fmin)))
        opti.solver('ipopt', self.solverOptions)
        sol = opti.solve()
        return sol.value(x[:nx]), sol.value(x[-nu:])
    
    def solve_f(self, initial_x):
        self.opti_f.set_value(self.x0,  initial_x)
        sol = self.opti_f.solve()
        return sol.value(self.U[0])
    
    def system_step(self, x0, u) -> np.ndarray:
        return self.A_ @ x0 + self.B_ @ u
