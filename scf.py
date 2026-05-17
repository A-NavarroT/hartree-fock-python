import numpy as np
from fock_matrix import build_density, build_fock, electronic_energy


# Symmetric orthogonalizer S^{-1/2} (eq. 21)

def orthogonalizer(S):
    eigenvalues, L = np.linalg.eigh(S)   # diag S (sym) -> eigenval, eigenvec
    X = np.diag(eigenvalues ** -0.5)      # X diag matrix
    return L @ X @ L.T                    # S^{-1/2} = L * X * L^T   (eq. 21)


# Run the closed-shell RHF SCF 
# Returns a dict with keys: C, P, F, orbital_energies, E_elec, E_tot, n_iter
def run_scf(data, max_iter=50, conv_thr=1e-6):
    S   = data['S']
    T   = data['T']
    V   = data['V']
    eri = data['ERI']
    v_nn  = data['v_nn']
    n_occ = data['n_electrons'] // 2

# Init guess
    H_core     = T + V                                      
    S_inv_sqrt = orthogonalizer(S)                         

    
    F_prime                    = S_inv_sqrt.T @ H_core @ S_inv_sqrt 
    orbital_energies, C_prime  = np.linalg.eigh(F_prime)            
    C                          = S_inv_sqrt @ C_prime                
    P_old                      = build_density(C, n_occ)             

    # First Fock matrix 
    F = build_fock(H_core, P_old, eri)                      

    print(f"\n[run_scf] Starting SCF  (max_iter={max_iter}, conv_thr={conv_thr:.0e})")
    print(f"  {'Cycle':>5}  {'delta_P':>14}  {'E_elec':>16}  {'E_tot':>16}")

    converged = False
    for iteration in range(1, max_iter + 1):

        # Transform, diagonalise, back-transform 
        F_prime                    = S_inv_sqrt.T @ F @ S_inv_sqrt  
        orbital_energies, C_prime  = np.linalg.eigh(F_prime)        
        C                          = S_inv_sqrt @ C_prime            

        # New density and energies using the current F
        P_new   = build_density(C, n_occ)                   
        E_elec  = electronic_energy(P_new, H_core, F)       
        E_tot   = E_elec + v_nn                             
        delta_P = np.max(np.abs(P_new - P_old))

        print(f"  {iteration:>5}  {delta_P:>14.10f}  {E_elec:>16.10f}  {E_tot:>16.10f}")

        
        if delta_P < conv_thr:
            converged = True
            break

        
        F     = build_fock(H_core, P_new, eri)              
        P_old = P_new

    if converged:
        print(f"\n  [PASS] SCF converged in {iteration} cycle(s).")
    else:
        print(f"\n  [FAIL] SCF did NOT converge after {max_iter} cycles.")

    print(f"  E_elec = {E_elec:.10f}")
    print(f"  E_tot  = {E_tot:.10f}")
    print(f"  Orbital energies: {orbital_energies}")

    return {
        'C'               : C,
        'P'               : P_new,
        'F'               : F,
        'orbital_energies': orbital_energies,
        'E_elec'          : E_elec,
        'E_tot'           : E_tot,
        'n_iter'          : iteration,
    }

