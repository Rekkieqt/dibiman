import sys
import casadi as ca
from utils import *
from centralized import CentralizedProb
import numpy as np
from scipy.signal import cont2discrete

class ADMMProb(CentralizedProb):
    def __init__(self, H, dt, m, v_list, fmin):
        super().__init__(H, dt, m, v_list, fmin)
        self.rho = .9
        self.eps = 1e-4
        self.n_iters = 500

        a, b = zohActuator(dt)
        self.A_K, self.B_K = horizon_ss(a, b, H)

        self.Bm_nk = []
        idx_object = self.n_nodes * self.nx_actuator
        BmAm = self.A_[idx_object:]

        BmAm_list = np.hsplit(BmAm, self.n_nodes + 1)
        Bm_nk_list = BmAm_list[:-1]
        self.Am = horizon_ss_a(BmAm_list[-1], H)
        self.Bm_nk_list = [horizon_ss_b(Bm_nk, H) for Bm_nk in Bm_nk_list]

    def update_mu_k(self, mu_k, eq_res):
        return mu_k + self.rho * (eq_res)

    def update_lam_k(self, lam_k, eq_res):
        return lam_k + self.rho * (eq_res)

    def update_zm_k(self, eta_list, lam_list):
        return np.mean(eta_list) + 1/self.rho * np.mean(lam_list)

    def prob_x_k(self, A, B, Am, Bm):
        H = self.H
        A_ = sparsify(A)
        B_ = sparsify(B)
        Am_ = sparsify(Am)
        Bm_ = sparsify(Bm)
        E_eta = sparsify(augment_mat(self.nx_mass, H))
        E_x = sparsify(augment_mat(self.nx_actuator, H))

        opti = ca.Opti()
        nx = self.nx_actuator * (H + 1)
        nz = self.nx_mass * (H + 1)
        nu = self.nu_actuator * H
        nxu = self.nx_actuator * H

        x0 = opti.parameter(self.nx_actuator)
        eta0 = opti.parameter(self.nx_mass)
        f_sum = opti.parameter(nz)

        X = opti.variable(nx)
        U = opti.variable(nu)
        eta = opti.variable(nz)

        # Augmented parameters
        lam_k = opti.parameter(nz)
        mu_k = opti.parameter(nz)
        zm_k = opti.parameter(nz)

        obj_dyn_eq = (Am_ - ca.DM.eye(nz)) @ eta + Bm_ @ X[:nxu] - E_eta @ eta0 + f_sum

        # Cost function
        obj = 0
        obj += ca.sumsqr(X) +  ca.sumsqr(U)
        obj += (1/self.n_nodes) * ca.sumsqr(eta)
        obj += ca.dot(lam_k, eta - zm_k) + .5 * self.rho * ca.sumsqr(eta - zm_k)
        obj += ca.dot(mu_k, obj_dyn_eq) + .5 * self.rho * ca.sumsqr(obj_dyn_eq)
        # obj += self.rho * (Am_ @ eta + Bm_ @ X[:nxu] - E_eta @ eta0).T * x_nk

        opti.minimize(obj)
        # Unused force restriction
        # f_min_cas = ca.DM(np.array([self.fmin, self.fmin]))
        # opti.subject_to(ca.norm_2(self.G @ X[k]) >= f_min_cas)
        # Subject to the model/ discrete function
        # opti.subject_to(X[:self.nx_actuator] == x0)
        opti.subject_to((A_ - ca.DM.eye(nx)) @ X + B_ @ U - E_x @ x0 == 0)
        opti.solver('ipopt', self.solverOptions)

        # x0 params = x0, eta0
        # algorithm variables:
        # primal_optimized = x, eta
        # primal_fixed = x_nk, zm_k
        # dual = lam_k, mu_k
        initial_states = {'x0': x0, 'eta0': eta0}
        primal_states = {'f_sum': f_sum, 'zm_k': zm_k}
        dual_states = {'lam_k': lam_k, 'mu_k': mu_k}
        vars = {'X': X, 'U': U, 'eta': eta}
        return opti, initial_states, primal_states, dual_states, vars

    def create_admm_ocp(self):
        self.nodes = []
        for Bm_nk in self.Bm_nk_list:
            (prob_xn) = self.prob_x_k(self.A_K, self.B_K, self.Am, Bm_nk)
            self.nodes.append(prob_xn)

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
        x_nk_list  = [np.zeros(self.nx_actuator * self.H) for _ in range(n_nodes)]

        err = []
        k = 0
        err_max = float('inf')
        while k < self.n_iters and err_max > self.eps:
            for n, prob_xn in enumerate(self.nodes):
                (x_opti, xn0, xn_primals, xn_duals, vars) = prob_xn
                # Solve for xk and etak
                xsol = x_opti.solve()
                eta_nk = xsol.value(vars['eta'])
                x_nk = xsol.value(vars['X'])[:self.nx_actuator * self.H]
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
                x_opti.set_value(xn_primals['f_sum'], (mass_dyn - Bm_nk @ x_nk))
                x_opti.set_value(xn_duals['lam_k'], lam_nk_list[n])
                x_opti.set_value(xn_duals['mu_k'], mu_nk_list[n])

            err_max = np.max(err)
            err.clear()
            k += 1
        return np.array(u_star)
            

