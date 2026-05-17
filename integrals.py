import numpy as np
from boys import boys_f0


def prim_params(zeta_k, r_mu, zeta_l, r_nu):
    
    zeta = zeta_k + zeta_l
    xi   = zeta_k * zeta_l / zeta
    rP   = (zeta_k * r_mu + zeta_l * r_nu) / zeta
    r2   = np.dot(r_mu - r_nu, r_mu - r_nu)
    return zeta, xi, rP, r2


# Overlap of two primitive s-Gaussians (eq. 44)
def prim_S(zeta_k, r_mu, zeta_l, r_nu):
    zeta, xi, rP, r2 = prim_params(zeta_k, r_mu, zeta_l, r_nu)
    return np.exp(-xi * r2) * (np.pi / zeta) ** 1.5


# Kinetic energy of two primitive s-Gaussians (eq. 46)
def prim_T(zeta_k, r_mu, zeta_l, r_nu):
    zeta, xi, rP, r2 = prim_params(zeta_k, r_mu, zeta_l, r_nu)
    s = np.exp(-xi * r2) * (np.pi / zeta) ** 1.5     # S primitive
    return xi * (3.0 - 2.0 * xi * r2) * s


# Nuclear-attraction primitive for one nucleus I (eq. 51)
def prim_V(zeta_k, r_mu, zeta_l, r_nu, Z_I, r_I):
    zeta, xi, rP, r2 = prim_params(zeta_k, r_mu, zeta_l, r_nu)
    s     = np.exp(-xi * r2) * (np.pi / zeta) ** 1.5
    r_IP2 = np.dot(r_I - rP, r_I - rP)
    return -2.0 * Z_I * np.sqrt(zeta / np.pi) * s * boys_f0(zeta * r_IP2)  # eq. 51


# Two-electron repulsion primitive 
def prim_ERI(zeta_k, r_mu, zeta_l, r_nu,
             zeta_m, r_lam, zeta_n, r_sig):
    # bra  
    zeta,  xi,  rP, r2_mn = prim_params(zeta_k, r_mu, zeta_l, r_nu)
    K_bra = np.sqrt(2.0) * np.pi ** 1.25 / zeta * np.exp(-xi * r2_mn)

    # ket  
    zeta_p, xi_p, rQ, r2_ls = prim_params(zeta_m, r_lam, zeta_n, r_sig)
    K_ket = np.sqrt(2.0) * np.pi ** 1.25 / zeta_p * np.exp(-xi_p * r2_ls)

    # combined  
    rho  = zeta * zeta_p / (zeta + zeta_p)
    rPQ2 = np.dot(rP - rQ, rP - rQ)

    return K_bra * K_ket / np.sqrt(zeta + zeta_p) * boys_f0(rho * rPQ2)  # eq. 57


def compute_integrals(mol):
    nb             = mol['n_basis']
    basis          = mol['basis']          
    coords         = mol['coords']         
    atomic_numbers = mol['atomic_numbers']
    natoms         = mol['natoms']

    S   = np.zeros((nb, nb))
    T   = np.zeros((nb, nb))
    V   = np.zeros((nb, nb))
    ERI = np.zeros((nb, nb, nb, nb))

    # One-electron integrals
    for mu in range(nb):
        r_mu = basis[mu]['center']
        for nu in range(mu, nb):
            r_nu = basis[nu]['center']
            s_val = 0.0
            t_val = 0.0
            v_val = 0.0
            # Double loop over primitives 
            for zeta_k, d_k in zip(basis[mu]['zeta'], basis[mu]['djk']):
                for zeta_l, d_l in zip(basis[nu]['zeta'], basis[nu]['djk']):
                    d_kl   = d_k * d_l
                    s_prim = prim_S(zeta_k, r_mu, zeta_l, r_nu)
                    t_prim = prim_T(zeta_k, r_mu, zeta_l, r_nu)
                    s_val += d_kl * s_prim
                    t_val += d_kl * t_prim
                    # Triple loop (add nuclear attraction from every nucleu)
                    for I in range(natoms):
                        v_val += d_kl * prim_V(
                            zeta_k, r_mu, zeta_l, r_nu,
                            atomic_numbers[I], coords[I])

            
            S[mu, nu] = S[nu, mu] = s_val
            T[mu, nu] = T[nu, mu] = t_val
            V[mu, nu] = V[nu, mu] = v_val

    # Two-electron integrals
    for mu in range(nb):
        for nu in range(mu + 1):
            idx_mn = mu * (mu + 1) // 2 + nu
            for lam in range(nb):
                for sig in range(lam + 1):
                    idx_ls = lam * (lam + 1) // 2 + sig
                    if idx_mn < idx_ls:
                        continue   
                    val = 0.0
                    
                    for zeta_k, d_k in zip(basis[mu]['zeta'],  basis[mu]['djk']):
                        for zeta_l, d_l in zip(basis[nu]['zeta'],  basis[nu]['djk']):
                            for zeta_m, d_m in zip(basis[lam]['zeta'], basis[lam]['djk']):
                                for zeta_n, d_n in zip(basis[sig]['zeta'], basis[sig]['djk']):
                                    val += (d_k * d_l * d_m * d_n *
                                            prim_ERI(
                                                zeta_k, basis[mu]['center'],
                                                zeta_l, basis[nu]['center'],
                                                zeta_m, basis[lam]['center'],
                                                zeta_n, basis[sig]['center']))

                   
                    ERI[mu,  nu,  lam, sig] = val
                    ERI[mu,  nu,  sig, lam] = val
                    ERI[nu,  mu,  lam, sig] = val
                    ERI[nu,  mu,  sig, lam] = val
                    ERI[lam, sig, mu,  nu]  = val
                    ERI[lam, sig, nu,  mu]  = val
                    ERI[sig, lam, mu,  nu]  = val
                    ERI[sig, lam, nu,  mu]  = val

    mol['S']   = S
    mol['T']   = T
    mol['V']   = V
    mol['ERI'] = ERI

    print(f"[compute_integrals] done")
    print(f"  trace(S)   = {np.trace(S):.6f}  (expected {nb})")
    print(f"  ERI min    = {ERI.min():.10f}")
    print(f"  ERI max    = {ERI.max():.10f}")

    return S, T, V, ERI
