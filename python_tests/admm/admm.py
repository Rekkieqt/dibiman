import sys
import casadi as ca
from utils import *
from centralized import CentralizedProb
import numpy as np
from scipy.signal import cont2discrete
from scipy.sparse import identity as eye

class ADMMProb(CentralizedProb):
    def __init__(self, H, dt, m, v_list, fmin, solver_params):
        super().__init__(H, dt, m, act_list, fmin)
        self.rho = .9
        self.eps = 1e-4
        self.n_iters = 2

        a, b = zohActuator(dt)
        self.A_K, self.B_K = horizon_ss(a, b, H)

        # Create Sparse Scipy matrices
        Bm_nk_list = np.hsplit(self.Bm, self.n_nodes)
        self.Am = sparsify_sp(horizon_ss_a(self.Am, H)) - eye(self.nx * (H + 1))
        self.Bm_nk_list = [sparsify_sp(horizon_ss_a(Bm_nk, H)) for Bm_nk in Bm_nk_list]
        self.E = sparsify_sp(augment_mat(self.nx_mass, H))

    def update_mu_k(self, mu_k, eq_res):
        if mu_k is not None:
            mu_next = mu_k + self.rho * eq_res
            return mu_next, np.linalg.norm(mu_next)
        else:
            mu_update = self.rho * eq_res
            return mu_update, np.linalg.norm(mu_update)

    def update_lam_k(self, lam_k, eta_l, zm_k):
        if lam_k is not None:
            lam_next = lam_k + self.rho * (eta_l - zm_k)
            return lam_next, np.linalg.norm(lam_next - lam_k)
        else:
            lam_update = self.rho * (eta_l - zm_k)
            return lam_update, np.linalg.norm(lam_update)

    def update_zm_k(self, zm_k, eta_l, lam_l):
        # eq here explicutly
        if None in lam_l:
            zm_update = np.mean(eta_l, axis=0)
            return zm_update, np.linalg.norm(zm_update - zm_k)
        else:
            zm_next = np.mean(eta_l, axis=0) + 1/self.rho * np.mean(lam_l, axis=0)
            return zm_next, np.linalg.norm(zm_next - zm_k)

    def prob_x_k(self, A, B, Am, Bm, E):
        H = self.H
        nx = self.nx_actuator * (H + 1)
        nz = self.nx_mass * (H + 1)
        nu = self.nu_actuator * H
        nxu = self.nx_actuator * H

        A_ = sparsify_ca(A - eye(nx))
        B_ = sparsify_ca(B)
        Am_ = sparsify_ca(Am)
        Bm_ = sparsify_ca(Bm)
        E_ = sparsify_ca(E)

        opti = ca.Opti()

        x0 = opti.parameter(self.nx_actuator)
        eta0 = opti.parameter(self.nx_mass)
        f_net = opti.parameter(nz)

        X = opti.variable(nx)
        U = opti.variable(nu)
        eta = opti.variable(nz)

        # Augmented parameters
        lam_k = opti.parameter(nz)
        mu_k = opti.parameter(nz)
        zm_k = opti.parameter(nz)

        obj_dyn_eq = Am_ @ eta + Bm_ @ X - E_ @ eta0 + f_net

        # Cost function
        obj = 0
        obj += ca.sumsqr(X) +  ca.sumsqr(U)
        obj += (1/self.n_nodes) * ca.sumsqr(eta)
        obj += ca.dot(lam_k, eta - zm_k) + .5 * self.rho * ca.sumsqr(eta - zm_k)
        obj += ca.dot(mu_k, obj_dyn_eq) + .5 * self.rho * ca.sumsqr(obj_dyn_eq)

        opti.minimize(obj)
        opti.subject_to(A_ @ X + B_ @ U - E_ @ x0 == 0)
        opti.solver('ipopt', self.solverOptions)

        # x0 params = x0, eta0
        # algorithm variables:
        # primal_optimized = x, eta
        # primal_fixed = x_nk, zm_k
        # dual = lam_k, mu_k
        # initial_states = {'x0': x0, 'eta0': eta0}
        # primal_states = {'f_net': f_net, 'zm_k': zm_k}
        # dual_states = {'lam_k': lam_k, 'mu_k': mu_k}
        # updated_vars = {'X': X, 'eta': eta}
        prob_xn = {'x0' : (x0, eta0),
                   'p'  : (zm_k, f_net), 
                   'd'  : (lam_k, mu_k),
                   'xn' : (X, eta),
                   'u'  : U,
                   'Bm' : Bm,
                   'opt': opti}
        return prob_xn

    def create_admm_ocp(self):
        self.nodes = []
        for Bm_nk in self.Bm_nk_list:
            prob_xn = self.prob_x_k(self.A_K, self.B_K, self.Am, Bm_nk, self.E)
            self.nodes.append(prob_xn)

    def set_initial(x0_l, zm0):
        # for x0, prob_xn in zip(xn0_l, self.nodes):
        for x0, prob_xn in zip(xn0_l, self.nodes):
            opti = prob_xn['opt']
            (x0_p, zm0_p) = prob_xn['x0']
            opti.set_value(x0_p, x0)
            opti.set_value(zm0_p, zm0)

            (lam_k, mu_k) = prob_xn['p']
            opti.set_value(lam_k, 0)
            opti.set_value(mu_k, 0)

            (zm_k, f_net) = prob_xn['d']
            opti.set_value(zm_k, 0)
            opti.set_value(f_net, 0)

    def admm_solve_f(self, x0_f):
        n = self.n_nodes
        nx = self.nx_actuator * (self.H + 1)

        x0_f_l = np.split(x0_f, n + 1)[:-1]
        (xn0_l, zm0) = (x0_f_l[:-1], x0_f_l[-1])
        self.set_initial(xn0_l, zm0)

        x_n_l = [np.zeros(nz) for _ in range(n)]
        eta_n_l = [np.zeros(nz) for _ in range(n)]
        x_n_l_prev = [np.zeros(nz) for _ in range(n)]
        eta_n_l_prev = [np.zeros(nz) for _ in range(n)]
        mu_n_l = [None] * n
        lam_n_l = [None] * n
        zm_k = 0
        err_max = float('inf'); k = 0
        while k < self.n_iters and err_max > self.eps:
            err_l = []

            x_n_l_new = []
            x_n_l_new = []
            f_ap = 0

            # xk+1
            for i, prob_xn in enumerate(self.nodes):
                xsol = prob_xn['opti'].solve()
                (x_n, eta_n) = prob_xn['x']
                x_n_l_new.append(xsol.value(x_n))
                eta_n_l.append(xsol.value(eta_n))
                f_ap += prob_xn['Bm'] @ x_n_l[-1]

            # xmk+1
            zm_nxt, err_zm = self.update_zm_k(zm_k, eta_n_l, lam_n_l)
            err_l.append(err_zm)

            # lamk+1, muk+1
            for eta_n, lam_n, mu_n in zip(eta_n_l, lam_n_l, mu_n_l):
                obj_res = self.Am @ eta_n + f_ap - self.E @ zm0
                lam_next, err_lam = update_lam_k(lam_n, eta_n, zm_k)
                mu_next, err_mu = update_mu_k(mu_n, obj_res)
                lam_n_l.append(lam_next)
                mu_n_l.append(mu_next)
                err_l.append(err_lam)
                err_l.append(err_mu)

            # update lamk+1 and muk+1
            for prob_xn, x_n, lam_n, mu_n in zip(self.nodes, x_n_l, lam_n_l, mu_n_l):
                (lam_k, mu_k) = prob_xn['p']
                opti.set_value(lam_k, lam_n)
                opti.set_value(mu_k, mu_n)

                f_ap_n = f_ap - prob_xn['Bm'] @ x_n
                (zm, f_net) = prob_xn['d']
                opti.set_value(zm, zm_nxt)
                opti.set_value(f_net, f_ap_n)

            # x and eta err
            if not x_n_l_p:
                for x_n, eta_n in zip(x_n_l, eta_n_l):
                    err_l.append(np.linalg.norm(x_n))
                    err_l.append(np.linalg.norm(eta_n))
            else:
                for x_n, eta_n, x_n_prev, eta_n_prev in zip(x_n_l, eta_n_l, x_n_l_p, eta_n_l_p):
                    err_l.append(np.linalg.norm(x_n - x_n_prev))
                    err_l.append(np.linalg.norm(eta_n - eta_n_prev))

            # cleanup
            x_n_l_p = x_n_l.copy()
            eta_n_l_p = eta_n_l.copy()

            zm_k = zm_nxt.copy()
            k += 1
            err_max = np.max(err_l)
            x_n_l.clear()
            eta_n_l.clear()
            err_l.clear()
            lam_n_l.pop(0)
            lam_n_l.pop(0)
            mu_n_l.pop(0)
            mu_n_l.pop(0)
            f_ap = 0

        u_star = []
        for prob_xn in self.nodes:
            u = prob_xn['u']
            u_star.append(prob_xn['opti'].value(u)[0])
        return np.array(u_star)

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
