import numpy as np

def nuclear_repulsion_gradient(coords, atomic_numbers):
    natoms = len(atomic_numbers)
    grad = np.zeros((natoms, 3))
    for a in range(natoms):
        for b in range(natoms):
            if a == b:
                continue
            r_ab = coords[a] - coords[b]
            dist = np.linalg.norm(r_ab)
            grad[a] -= atomic_numbers[a] * atomic_numbers[b] * r_ab / dist**3  # eq. 35
    return grad


def energy_gradient(data, scf_result):
    coords         = data['coords']
    atomic_numbers = data['atomic_numbers']
    dS             = data['dS']
    dT             = data['dT']
    dV             = data['dV']
    dERI           = data['dERI']

    P     = scf_result['P']
    C     = scf_result['C']
    eps   = scf_result['orbital_energies']
    n_occ = data['n_electrons'] // 2
    natoms = data['natoms']

    # Build Q matrix 
    C_occ   = C[:, :n_occ]
    eps_occ = eps[:n_occ]
    Q = 2.0 * (C_occ * eps_occ) @ C_occ.T  # eq. 30

    grad_T  = np.zeros((natoms, 3))   
    grad_V  = np.zeros((natoms, 3))  
    grad_S  = np.zeros((natoms, 3))   
    grad_2e = np.zeros((natoms, 3))   

    # Terms 1-3: vectorised over (mu, nu), explicit loop over (A, c)
    for A in range(natoms):
        for c in range(3):
            grad_T[A, c] =  np.sum(P * dT[:, :, A, c])  
            grad_V[A, c] =  np.sum(P * dV[:, :, A, c])   
            grad_S[A, c] = -np.sum(Q * dS[:, :, A, c])  

    # Two-electron
    for A in range(natoms):
        for c in range(3):
            dERI_Ac  = dERI[:, :, :, :, A, c]  # (nb, nb, nb, nb)
            
            coulomb  = np.tensordot(P, dERI_Ac, axes=([0, 1], [2, 3]))
            
            exchange = np.tensordot(P, dERI_Ac, axes=([0, 1], [1, 3]))
            grad_2e[A, c] = 0.5 * np.sum(P * (coulomb - 0.5 * exchange))  # eq. 71

    # Nuclear repulsion gradient 
    grad_nn = nuclear_repulsion_gradient(coords, atomic_numbers)

    # Total gradient 
    grad_total = grad_T + grad_V + grad_S + grad_2e + grad_nn

    atom_symbols = data['atom_symbols']
    print("\n[energy_gradient] Gradient contributions (Hartree/Bohr):")
    print_grad("Kinetic",            atom_symbols, grad_T)
    print_grad("Nuclear-attraction", atom_symbols, grad_V)
    print_grad("Overlap (Lagr.)",    atom_symbols, grad_S)
    print_grad("Two-electron",       atom_symbols, grad_2e)
    print_grad("Nuclear repulsion",  atom_symbols, grad_nn)
    print_grad("TOTAL",              atom_symbols, grad_total)

    return grad_total, {
        'grad_T' : grad_T,
        'grad_V' : grad_V,
        'grad_S' : grad_S,
        'grad_2e': grad_2e,
        'grad_nn': grad_nn,
    }


# Print a gradient array with atom labels
def print_grad(label, atom_symbols, grad):
    print(f"  {label}:")
    for i, sym in enumerate(atom_symbols):
        print(f"    {sym}  {grad[i,0]:12.8f}  {grad[i,1]:12.8f}  {grad[i,2]:12.8f}")

