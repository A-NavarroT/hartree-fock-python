import numpy as np


# Density matrix P
# Only the first n_occ columns of C (occupied orbitals) contribute
def build_density(C, n_occ):
    nb = C.shape[0] # gives number of rows (C is nb x nb)
    P  = np.zeros((nb, nb))
    for la in range(nb):
        for si in range(nb):
            P[la, si] = 2.0 * sum(C[la, a] * C[si, a] for a in range(n_occ))  # eq. 18
    return P


# Fock matrix (F)
def build_fock(H_core, P, eri):
    n_basis = H_core.shape[0]
    F = H_core.copy()
    for mu in range(n_basis):
        for nu in range(n_basis):
            coulomb  = 0.0
            exchange = 0.0
            for la in range(n_basis):
                for si in range(n_basis):
                    coulomb  += P[la, si] * eri[mu, nu, la, si]   
                    exchange += P[la, si] * eri[mu, la, nu, si]   
            F[mu, nu] += coulomb - 0.5 * exchange                 # eq. 19
    return F


# Electronic energy 
def electronic_energy(P, H_core, F):
    nb = P.shape[0]
    e  = 0.0
    for mu in range(nb):
        for nu in range(nb):
            e += P[mu, nu] * (H_core[mu, nu] + F[mu, nu]) # eq. 22
    return 0.5 * e


# Q matrix
def build_q_matrix(C, orbital_energies, n_occ):
    nb = C.shape[0]
    Q  = np.zeros((nb, nb))
    for mu in range(nb):
        for nu in range(nb):
            Q[mu, nu] = 2.0 * sum(orbital_energies[a] * C[mu, a] * C[nu, a]
                                   for a in range(n_occ)) # eq. 30
    return Q

