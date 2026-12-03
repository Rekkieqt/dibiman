import sys
import casadi as ca
from utils import *
from centralized import CentralizedProb
import numpy as np
from scipy.signal import cont2discrete
from scipy.sparse import identity as eye
from copy import deepcopy

# x_n_prev   = deepcopy(x_n_l)
class TestProb(CentralizedProb):
    def __init__(self, H, dt, m, act_list, fmin, solver_params):
        super().__init__(H, dt, m, act_list, fmin)
        a, b = zohActuator(dt)
        self.A_K, self.B_K = horizon_ss(a, b, H)

        # Create Sparse Scipy matrices
        Bm_nk_list = np.hsplit(self.Bm, self.n_nodes)
        self.Am_ = sparsify_sp(horizon_ss_a(self.Am, H)) - eye(self.nx_mass * (H + 1))
        self.Bm_nk_list = [sparsify_sp(horizon_ss_a(Bm_nk, H)) for Bm_nk in Bm_nk_list]
        self.nx_state = self.n_nodes * self.nx_actuator + self.nx_mass
        self.E = sparsify_sp(augment_mat(self.nx_state, H))
        self.opti, self.x0, self.vars = self.prob_x_(horizon_ss_a(self.A_, H),
                                                     horizon_ss_b(self.B_, H),
                                                     self.E)


    def prob_x_(self, A, B, E):
        H = self.H
        nx = self.nx_state * (H + 1)
        nu = self.n_nodes * self.nu_actuator * H

        A_ = ca.DM(A - ca.DM.eye(nx))
        B_ = ca.DM(B)
        E_ = ca.DM(E)

        opti = ca.Opti()

        # State Space initial state
        x0 = opti.parameter(self.nx_state)

        # Local variables
        X = opti.variable(nx)
        U = opti.variable(nu)

        # Cost function
        obj = 0
        obj += ca.sumsqr(X) + ca.sumsqr(U)

        opti.minimize(obj)
        opti.subject_to(A_ @ X + B_ @ U + E_ @ x0 == 0)
        opti.solver('ipopt', self.solverOptions)

        return opti, x0, (X, U)

    def solve_f(self, x0):
        (_, u) = self.vars
        self.opti.set_value(self.x0, x0)
        self.opti.solve()
        return self.opti.value(u)[:self.n_nodes * self.nu_actuator]

