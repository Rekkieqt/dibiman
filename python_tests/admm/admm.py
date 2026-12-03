import sys
import casadi as ca
from utils import *
from centralized import CentralizedProb
import numpy as np
from scipy.signal import cont2discrete
from scipy.sparse import identity as eye
from copy import deepcopy

# x_n_prev   = deepcopy(x_n_l)
class ADMMProb(CentralizedProb):
    def __init__(self, H, dt, m, act_list, fmin, solver_params):
        super().__init__(H, dt, m, act_list, fmin)
        self.rho = .8
        self.tau = 1
        self.eps = 1e-4
        self.n_iters = 250

        a, b = zohActuator(dt)
        self.A_K, self.B_K = horizon_ss(a, b, H)

        # Create Sparse Scipy matrices
        Bm_nk_list = np.hsplit(self.Bm, self.n_nodes)
        self.Am_ = sparsify_sp(horizon_ss_a(self.Am, H)) - eye(self.nx_mass * (H + 1))
        self.Bm_nk_list = [sparsify_sp(horizon_ss_a(Bm_nk, H)) for Bm_nk in Bm_nk_list]
        self.E = sparsify_sp(augment_mat(self.nx_mass, H))

    def update_mu_k(self, mu_k, eq_res):
        return mu_k + self.tau * self.rho * eq_res

    def update_lam_k(self, lam_k, eta_l, zm_k):
        return lam_k + self.tau * self.rho * (eta_l - zm_k)

    def update_zm_k(self, zm_k, eta_l, lam_l):
        # eq here explicutly
        zm_next = np.mean(eta_l, axis=0) + 1/self.rho * np.mean(lam_l, axis=0)
        return zm_next, np.linalg.norm(zm_next - zm_k)

    def prob_x_k(self, A, B, Am, Bm, E):
        H = self.H
        nx = self.nx_actuator * (H + 1)
        nz = self.nx_mass * (H + 1)
        nu = self.nu_actuator * H

        A_ = ca.DM(A - ca.DM.eye(nx))
        B_ = ca.DM(B)
        Am_ = ca.DM(Am)
        Bm_ = ca.DM(Bm)
        E_ = ca.DM(E)

        opti = ca.Opti()

        # State Space initial state
        x0 = opti.parameter(self.nx_actuator)
        eta0 = opti.parameter(self.nx_mass)

        # Primal variables
        zm_k = opti.parameter(nz)
        f_net = opti.parameter(nz)

        # Local variables
        X = opti.variable(nx)
        U = opti.variable(nu)
        eta = opti.variable(nz)

        # Dual Variables
        lam_k = opti.parameter(nz)
        mu_k = opti.parameter(nz)

        obj_dyn_eq = Am_ @ eta + Bm_ @ X + E_ @ eta0 + f_net

        # Cost function
        obj = 0
        obj += ca.sumsqr(X) + ca.sumsqr(U)
        obj += (1/self.n_nodes) * ca.sumsqr(eta)
        obj += ca.dot(lam_k, eta - zm_k) + .5 * self.rho * ca.sumsqr(eta - zm_k)
        obj += ca.dot(mu_k, obj_dyn_eq) + .5 * self.rho * ca.sumsqr(obj_dyn_eq)

        opti.minimize(obj)
        opti.subject_to(A_ @ X + B_ @ U + E_ @ x0 == 0)
        opti.solver('ipopt', self.solverOptions)

        # x0 params = x0, eta0
        # algorithm variables:
        # primal_optimized = x, eta
        # primal_fixed = x_nk, zm_k
        # dual = lam_k, mu_k
        prob_xn = {'x0' : (x0, eta0),
                   'p'  : (zm_k, f_net), 
                   'd'  : (lam_k, mu_k),
                   'x' : (X, eta),
                   'u'  : U,
                   'Bm' : Bm,
                   'opti': opti}
        return prob_xn

    def create_admm_ocp(self):
        self.nodes = []
        for Bm_nk in self.Bm_nk_list:
            prob_xn = self.prob_x_k(self.A_K, self.B_K, self.Am_, Bm_nk, self.E)
            self.nodes.append(prob_xn)

    def set_initial(self, xn0_l, zm0):
        # for x0, prob_xn in zip(xn0_l, self.nodes):
        for x0, prob_xn in zip(xn0_l, self.nodes):
            opti = prob_xn['opti']
            (x0_p, zm0_p) = prob_xn['x0']
            opti.set_value(x0_p, x0)
            opti.set_value(zm0_p, zm0)

            (lam_k, mu_k) = prob_xn['d']
            opti.set_value(lam_k, 0)
            opti.set_value(mu_k, 0)

            (zm_k, f_net) = prob_xn['p']
            opti.set_value(zm_k, 0)
            opti.set_value(f_net, 0)

    def admm_solve_f(self, x0_f):
        n = self.n_nodes
        nx = self.nx_actuator * (self.H + 1)
        nz = self.nx_mass * (self.H + 1)

        x0_f_l = np.split(x0_f, n + 1)
        zm0 = x0_f_l[-1]
        xn0_l = x0_f_l[:-1]
        self.set_initial(xn0_l, zm0)

        x_n_l = [np.zeros(nx) for _ in range(n)]
        eta_n_l = [np.zeros(nz) for _ in range(n)]
        x_n_l_prev = [np.zeros(nx) for _ in range(n)]
        eta_n_l_prev = [np.zeros(nz) for _ in range(n)]
        mu_n_l = [np.zeros(nz) for _ in range(n)]
        lam_n_l = [np.zeros(nz) for _ in range(n)]
        f_l = [np.zeros(nz) for _ in range(n)]

        zm_k = 0
        obj_res = 0
        err_max = float('inf'); k = 0

        while k < self.n_iters and err_max > self.eps:
            err_l = []
            f_ap = 0

            # xk+1
            for i, prob_xn in enumerate(self.nodes):
                xsol = prob_xn['opti'].solve()
                (x_n, eta_n) = prob_xn['x']
                x_n_l[i] = xsol.value(x_n)
                eta_n_l[i] = xsol.value(eta_n)
                f_ap += prob_xn['Bm'] @ x_n_l[i]
                if (i + 1 < self.n_nodes):
                    opti = self.nodes[i + 1]['opti']
                    _, f_net = self.nodes[i + 1]['p']
                    opti.set_value(f_net, f_ap)
                err_l.append(np.linalg.norm(x_n_l[i] - x_n_l_prev[i]))
                err_l.append(np.linalg.norm(eta_n_l[i] - eta_n_l_prev[i]))

            # xmk+1
            zm_nxt, err_zm = self.update_zm_k(zm_k, eta_n_l, lam_n_l)
            err_l.append(err_zm)

            # lamk+1, muk+1
            for n, (eta_n) in enumerate(eta_n_l):
                obj_res = self.Am_ @ eta_n + f_ap + self.E @ zm0
                lam_next = self.update_lam_k(lam_n_l[n], eta_n, zm_k)
                mu_next = self.update_mu_k(mu_n_l[n], obj_res)
                err_l.append(np.linalg.norm(lam_next - lam_n_l[n]))
                err_l.append(np.linalg.norm(mu_next - mu_n_l[n]))
                err_l.append(np.linalg.norm(obj_res))
                lam_n_l[n] = lam_next
                mu_n_l[n] = mu_next

            # update lamk+1 and muk+1
            for prob_xn, x_n, lam_n, mu_n in zip(self.nodes, x_n_l, lam_n_l, mu_n_l):
                opti = prob_xn['opti']
                (lam_k, mu_k) = prob_xn['d']
                opti.set_value(lam_k, lam_n)
                opti.set_value(mu_k, mu_n)
                f_ap_n = f_ap - prob_xn['Bm'] @ x_n
                (zm, f_net) = prob_xn['p']
                opti.set_value(zm, zm_nxt)
                opti.set_value(f_net, f_ap_n)

            # x and eta err
            x_n_l_prev = deepcopy(x_n_l)
            eta_n_l_prev = deepcopy(eta_n_l)

            # cleanup
            zm_k = zm_nxt.copy()
            err_max = np.max(err_l)
            k += 1

        print(err_max)
        print(k)
        u_star = []
        for prob_xn in self.nodes:
            u = prob_xn['u']
            (x, eta) = prob_xn['x']
            prob_xn['opti'].solve()
            u_star.append(prob_xn['opti'].value(u)[0])
        
        return np.array(u_star)

'''
    def admm_solve(self, start_state_X):
        n_nodes = self.n_nodes
        start_state_X_list = np.split(start_state_X, n_nodes + 1)
        start_state_mass = start_state_X_list[-1]
        start_state_nodes = start_state_X_list[:-1]
        zm_initial = augment_mat(self.nx_mass, self.H) @ start_state_mass

        for n, prob_xn in enumerate(self.nodes):
            # initialize duals to 0
            # initialize primals to 0
            (x_opti, initial_x, xn_primals, xn_duals, _) = prob_xn
            x_opti.set_value(initial_x['eta0'], start_state_mass)
            # set up x0
            x_opti.set_value(initial_x['x0'], start_state_nodes[n])
            for x_prim, x_dual in zip(xn_primals.values(), xn_duals.values()):
                x_opti.set_value(x_prim, 0)
                x_opti.set_value(x_dual, 0)

        nz = self.nx_mass * (self.H + 1)
        u_star = [None] * n_nodes
        zm_k = np.zeros(nz)
        eta_nk_list = [np.zeros(nz) for _ in range(n_nodes)]
        lam_nk_list = [np.zeros(nz) for _ in range(n_nodes)]
        mu_nk_list  = [np.zeros(nz) for _ in range(n_nodes)]
        x_nk_list  = [np.zeros(nz) for _ in range(n_nodes)]

        err = []
        k = 0
        err_max = float('inf')
        while k < self.n_iters and err_max > self.eps:
            for n, prob_xn in enumerate(self.nodes):
                (x_opti, xn0, xn_primals, xn_duals, vars) = prob_xn
                # Solve for xk and etak
                xsol = x_opti.solve()
                eta_nk = xsol.value(vars['eta'])
                x_nk = xsol.value(vars['X'])
                u_star[n] = xsol.value(vars['U'][:self.nu_actuator])

                err.append(np.linalg.norm(eta_nk_list[n] - eta_nk))
                err.append(np.linalg.norm(x_nk_list[n] - x_nk))
                eta_nk_list[n] = eta_nk
                x_nk_list[n] = x_nk

            # update zm_k
            zm_k_next = self.update_zm_k(eta_nk_list, lam_nk_list)
            err.append(np.linalg.norm(zm_k - zm_k_next))
            zm_k = zm_k_next

            # calculate total influence on the mass
            mass_dyn = 0
            for n in range(n_nodes):
                mass_dyn += self.Bm_nk_list[n] @ x_nk_list[n]

            # update dual variables
            for n, prob_xn in enumerate(self.nodes):
                eq_res = (self.Am - np.eye(nz)) @ eta_nk_list[n] - zm_initial + mass_dyn # - Bm_nk @ x_nk)
                lam_nk = self.update_lam_k(lam_nk_list[n], eta_nk_list[n] - zm_k)
                mu_nk = self.update_mu_k(mu_nk_list[n], eq_res)

                err.append(np.linalg.norm(lam_nk_list[n] - lam_nk))
                err.append(np.linalg.norm(mu_nk_list[n] - mu_nk))
                lam_nk_list[n] = lam_nk
                mu_nk_list[n] = mu_nk

            # setup the next iteration
            for n, prob_xn in enumerate(self.nodes):
                (x_opti, initial_x, xn_primals, xn_duals, _) = prob_xn
                Bm_nk = self.Bm_nk_list[n]
                x_nk = x_nk_list[n]
                x_opti.set_value(xn_primals['zm_k'], zm_k)
                x_opti.set_value(xn_primals['f_net'], (mass_dyn - Bm_nk @ x_nk))
                x_opti.set_value(xn_duals['lam_k'], lam_nk_list[n])
                x_opti.set_value(xn_duals['mu_k'], mu_nk_list[n])

            err_max = np.max(err)
            err.clear()
            k += 1
        return np.array(u_star)

'''
