import numpy as np
import os
import casadi as ca
from scipy.signal import cont2discrete
# from scipy.lirefXimport block_diag

def actuator_ss() -> tuple[np.ndarray, np.ndarray]:
    A = np.array([[0, 1], [0, 0]])
    B = np.array([[0], [1]])
    return A, B

def object_ss(m, B, K) -> tuple[(np.ndarray, np.ndarray)]:
    a21 = -np.sum(K)/m;
    a22 = -np.sum(B)/m;
    Am = np.array([[0, 1], [a21, a22]])
    B_list = []
    for k, b in zip(K, B):
        B_list.append(np.array([[0, 0], [k/m, b/m]]))

    Bm = np.hstack(B_list)
    return Am, Bm

def zohActuator(dt) -> tuple[np.ndarray, np.ndarray]:
    A = np.array([[1, dt], [0, 1]])
    B = np.array([[.5 * dt ** 2], [dt]])
    return A, B

def zohObjectDynamics(m, B, K, dt) -> tuple[(np.ndarray, np.ndarray)]:
    a21 = -np.sum(K)/m;
    a22 = -np.sum(B)/m;
    A = np.array([[0, 1], [a21, a22]])
    Bm = []
    for k, b in zip(K, B):
        Bm.append(np.array([[0, 0], [k/m, b/m]]))

    Bfull = np.hstack(Bm)
    C = np.eye(2)
    D = np.zeros((2, len(K)))
    (Adisc, Bdisc, Cdisc, _, _) = cont2discrete((A, Bfull, C, D), dt)
    return Adisc, Bdisc
