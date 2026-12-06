import sys
import casadi as ca
from utils import *
from centralized import CentralizedProb
import numpy as np
from scipy.signal import cont2discrete
from scipy.sparse import identity as eye
from copy import deepcopy

# x_n_prev   = deepcopy(x_n_l)
class ADMMVariantP2(CentralizedProb):
    def __init__(self, H, dt, m, act_list, fmin, solver_params):
        super().__init__(H, dt, m, act_list, fmin)
        self.rho = .5
        self.eps = 1e-4
        self.n_iters = 500

        a, b = zohActuator(dt)
        self.A_K, self.B_K = horizon_ss(a, b, H)

        # Create Sparse Scipy matrices
        Bm_n_list = np.hsplit(self.Bm, self.n_nodes)
        self.Am_ = 1/self.n_nodes * (horizon_ss_a(self.Am, H)) - np.eye(self.nx_mass * (H + 1))
        self.H_n_list = [sparsify_sp(np.hstack((self.Am_, horizon_ss_a(Bm_n, H)))) for Bm_n in Bm_n_list]
        self.E = sparsify_sp(-augment_mat(self.nx_mass, H))

    def update_d(self, eq_res_l, b):
        n = len(eq_res_l)
        return np.mean(eq_res_l, axis=0) + 1/n * b

    def update_lam(self, lam_k, d_k):
        return lam_k + self.rho * d_k

    def prob_x(self, A, B, H, E):
        K = self.H
        nx = self.nx_actuator * (K + 1)
        nz = self.nx_mass * (K + 1)
        nu = self.nu_actuator * K

        A_ = ca.sparsify(ca.DM(A) - ca.DM.eye(nx)) # Actuator horizon A
        B_ = ca.sparsify(ca.DM(B)) # Actuator horizon B
        # Ai_ = ca.sparsify(1/n_nodes * ca.DM(Ai)) # Mass horizon A scaled 1/N
        # Bi_ = ca.sparsify(ca.DM(Bi)) # Mass horizon B for each act
        E_ = ca.sparsify(ca.DM(E)) # upscales initial state to horizon length
        H_ = ca.sparsify(ca.DM(H))

        opti = ca.Opti()

        # State Space initial state
        x0 = opti.parameter(self.nx_actuator)
        d_k = opti.parameter(nz)
        eta_k = opti.parameter(nz + nx)
        lam = opti.parameter(nz)

        X = opti.variable(nx)
        U = opti.variable(nu)
        Z = opti.variable(nz)
        eta = ca.vertcat(X, Z)

        eq_res = H_ @ eta - H_ @ eta_k + d_k

        # Cost function
        obj = 0
        obj += ca.sumsqr(X) + .2 * ca.sumsqr(U)
        obj += (1/self.n_nodes) * ca.sumsqr(Z)
        obj += ca.dot(lam, H_ @ eta) + .5 * self.rho * ca.sumsqr(eq_res)

        opti.minimize(obj)
        opti.subject_to(A_ @ X + B_ @ U - E_ @ x0 == 0)
        # opti.subject_to(eq_res)
        opti.solver('ipopt', self.solverOptions)

        prob_xn = {'x0'    : x0,
                   'd_k'   : d_k,
                   'eta_k' : eta_k,
                   'lam'   : lam,
                   'eta'   : eta,
                   'u'     : U,
                   'H'     : H,
                   'opti'  : opti}
        return prob_xn

    def create_admm_ocp(self):
        self.nodes = []
        for Hn in self.H_n_list:
            prob_x = self.prob_x(self.A_K, self.B_K, Hn, self.E)
            self.nodes.append(prob_x)

    def set_initial(self, x0_l):
        # for x0, prob_xn in zip(xn0_l, self.nodes):
        for x0, prob_x in zip(x0_l, self.nodes):
            opti = prob_x['opti']
            opti.set_value(prob_x['x0'], x0)
            opti.set_value(prob_x['d_k'], 0)
            opti.set_value(prob_x['eta_k'], 0)
            opti.set_value(prob_x['lam'], 0)

    def admm_solve_f(self, x0_f):
        n = self.n_nodes
        nu = self.nu_actuator
        nx = self.nx_actuator * (self.H + 1)
        nz = self.nx_mass * (self.H + 1)

        x0_f_l = np.split(x0_f, n + 1)
        zm0 = x0_f_l[-1]
        x0_l = x0_f_l[:-1]
        self.set_initial(x0_l)
        b = self.E @ zm0

        eta_l = [np.zeros(nz) for _ in range(n)]
        lam_l = [np.zeros(nz) for _ in range(n)]
        u_l = [0 for _ in range(n)]
        d = 0
        lam = 0

        obj_res = 0
        err_max = float('inf'); k = 0

        while k < self.n_iters and err_max > self.eps:
            err_l = []

            # etak+1
            for i, prob_x in enumerate(self.nodes):
                sol = prob_x['opti'].solve()
                eta_nxt = sol.value(prob_x['eta'])
                u_l[i] = sol.value(prob_x['u'][:nu])
                err_l.append(np.linalg.norm(eta_l[i] - eta_nxt[i]))
                eta_l[i] = eta_nxt

            # dk+1
            eq_res_l = [H @ eta for H, eta in zip(self.H_n_list, eta_l)]
            d_nxt = self.update_d(eq_res_l, b)
            err_l.append(np.linalg.norm(d - d_nxt))

            # lamk+1
            lam_nxt = self.update_lam(lam, d_nxt)
            err_l.append(np.linalg.norm(lam - lam_nxt))
            
            # update
            for i, prob_x in enumerate(self.nodes):
                opti = prob_x['opti']
                opti.set_value(prob_x['d_k'], d_nxt)
                # x_k = self.H_n_list[i] @ eta_l[i] 
                opti.set_value(prob_x['eta_k'], eta_l[i])
                opti.set_value(prob_x['lam'], lam_nxt)

            # cleanup
            lam = lam_nxt.copy()
            d = d_nxt.copy()
            err_max = np.max(err_l)
            k += 1

        print(err_max)
        print(k)
        return np.array(u_l)

