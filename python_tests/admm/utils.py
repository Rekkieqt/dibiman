import numpy as np
import os
import casadi as ca
from scipy.signal import cont2discrete
from scipy.linalg import block_diag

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

def horizon_ss_b(B, K) -> np.ndarray:
    nu_rows = B.shape[0]
    nu_cols = B.shape[1]
    B_ = block_diag(*(B for _ in range(K)))
    row_pad_B = np.zeros((nu_rows, nu_cols * K))
    B_ = np.block([[row_pad_B], [B_]])
    return B_

def horizon_ss_a(A, K) -> np.ndarray:
    nx = A.shape[0]
    A_ = block_diag(*(A for _ in range(K)))
    row_pad_A = np.zeros((nx, nx * (K + 1)))
    column_pad_A = np.zeros((nx * K, nx))
    A_ = np.block([[row_pad_A],[A_, column_pad_A]])
    return A_

def horizon_ss(A, B, K) -> tuple[(np.ndarray, np.ndarray)]:
    A_ = horizon_ss_a(A, K)
    B_ = horizon_ss_b(B, K)
    return (A_, B_)

def sparsify(M: np.ndarray) -> ca.DM:
    """Convert a dense numpy array to a CasADi DM with structural sparsity."""
    rows, cols = np.nonzero(M)
    sp = ca.Sparsity.triplet(M.shape[0], M.shape[1], rows.tolist(), cols.tolist())
    return ca.DM(sp, M[rows, cols].tolist())

def augment_mat(nx, K) -> ca.DM:
    return np.vstack((np.eye(nx), np.zeros((nx * K, nx))))
