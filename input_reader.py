# Reads *.input and *_extended.input
# Coords: Angs => Bohr (a.u)
# V_NN as eq 23

import numpy as np

ANGSTROM_TO_BOHR = 1.0 / 0.529177210903

def nuclear_repulsion_energy(coords, atomic_numbers):
    # coords: table w 1 row per atom and 3 columns (x,y,z)
    # atomic_numbers: Z of each atom
    
    natoms = len(atomic_numbers)
    v_nn = 0.0
    # setting in 0 the counter for summing v_nn values
    
    for i in range(natoms):
        for j in range(i + 1, natoms):
            # Counting couples w/o overcounting and repeating: upper triangle matrix
            # i = 0 => counting from i+1=0+1=1 to final (natoms) => 1,2,3 for natoms = 4
            r_ij = np.linalg.norm(coords[i] - coords[j]) # gives the norm (distance) between i an j atoms
            v_nn += atomic_numbers[i] * atomic_numbers[j] / r_ij # eq.23
    return v_nn


def read_extended_input(filename):

    
    lines = []
    
    with open(filename, 'r') as f: # "with" allow us to close the file as the block ends, even if an error occurs
        for line in f: # 'r' is only for reading (obv)
            clean_line = line.strip() # deletes spaces, tabs and line jumps
            
            if clean_line:
                lines.append(clean_line)
                
# at this point the file is closed
    mol = {} # dictionary for storing the info by tags

    # Scalar quantities
    for i, line in enumerate(lines):
        if "number of atoms" in line.lower():
            mol['natoms'] = int(lines[i + 1])
        if "overall charge" in line.lower():
            mol['charge'] = int(lines[i + 1])
        if "number of basis funcs" in line.lower():
            mol['n_basis'] = int(lines[i + 1])

    natoms = mol['natoms'] # is easier for using it later 
    nb     = mol['n_basis'] # also more efficient: it hasn't to acces to de dictionary

    # Atom block

    atom_symbols   = []
    atomic_numbers = []
    coords         = []

    for i, line in enumerate(lines):
        if "atom labels" in line.lower():
            for k in range(natoms):
                parts = lines[i + 1 + k].split()
                atom_symbols.append(parts[0])
                atomic_numbers.append(int(parts[1]))
                coords.append([float(parts[2]),
                               float(parts[3]),
                               float(parts[4])])
            break # this stop finding another line with "atom labels" wroten, which doesn't even exit

    mol['atom_symbols']   = atom_symbols
    mol['atomic_numbers'] = atomic_numbers
    mol['coords']         = np.array(coords) * ANGSTROM_TO_BOHR # np.array allows us to perform math operations
    mol['n_electrons']    = sum(atomic_numbers) - mol['charge']
    mol['v_nn']           = nuclear_repulsion_energy(
                                mol['coords'], atomic_numbers)

    atom_ind = [] #list that assigns for each bf, in which atom are based on
                  # e.g: 4 bf, 2 based on atom 0 and the other 2 based on atom 1 -> [0, 0, 1, 1]

    for i, line in enumerate(lines):
        if "basis set" in line.lower():
            j = i + 1
            while len(atom_ind) < nb:
                parts = lines[j].split()
                
                if len(parts) == 3 and parts[0].isdigit():
                    atom_ind.append(int(parts[2]) - 1)
                j += 1
            break

    mol['atom_ind'] = atom_ind

    
    # Integral arrays
    
    S    = np.zeros((nb, nb))
    T    = np.zeros((nb, nb))
    V    = np.zeros((nb, nb))
    ERI  = np.zeros((nb, nb, nb, nb))
    dS   = np.zeros((nb, nb, natoms, 3))
    dT   = np.zeros((nb, nb, natoms, 3))
    dV   = np.zeros((nb, nb, natoms, 3))
    dERI = np.zeros((nb, nb, nb, nb, natoms, 3))


    # Now we use a while loop, bc we can control the "jump" (i) of lines. W "for" loop we can't => allways follows the order of index "i"
    # That's bc since a section is found, we have to jump forward  a variable number of lines (not cte)
    
    i = 0
    while i < len(lines): 
        line = lines[i].lower()

        # Section A. Overlap 
        if "overlap integrals" in line and "derivatives" not in line: # Double condition for security. There is another line in inp w overlap integrals
            n = int(lines[i + 1])
            collected = 0
            k = i + 2
            while collected < n and k < len(lines): # stops when all data is collected or file is ended (later is for security, if the inp is not complete)
                parts = lines[k].split()
                if len(parts) == 3 and parts[0].isdigit(): # filters description lines
                    mu, nu = int(parts[0]) - 1, int(parts[1]) - 1
                    val    = float(parts[2])
                    S[mu, nu] = val
                    S[nu, mu] = val
                    collected += 1
                k += 1
            i = k

        # Section B. Kinetic 
        elif "kinetic integrals" in line:
            n = int(lines[i + 1])
            collected = 0
            k = i + 2
            while collected < n and k < len(lines):
                parts = lines[k].split()
                if len(parts) == 3 and parts[0].isdigit():
                    mu, nu = int(parts[0]) - 1, int(parts[1]) - 1
                    val    = float(parts[2])
                    T[mu, nu] = val
                    T[nu, mu] = val
                    collected += 1
                k += 1
            i = k

        # Section C. Nuclear attraction 
        elif "nuclear attraction" in line:
            n = int(lines[i + 1])
            collected = 0
            k = i + 2
            while collected < n and k < len(lines):
                parts = lines[k].split()
                if len(parts) == 3 and parts[0].isdigit():
                    mu, nu = int(parts[0]) - 1, int(parts[1]) - 1
                    val    = float(parts[2])
                    V[mu, nu] = val
                    V[nu, mu] = val
                    collected += 1
                k += 1
            i = k

        # Section D. Two-electron integrals
        elif "two-electron integrals" in line and "derivatives" not in line:
            n = int(lines[i + 1])
            collected = 0
            k = i + 2
            while collected < n and k < len(lines):
                parts = lines[k].split()
                if len(parts) == 5 and parts[0].isdigit():
                    mu, nu   = int(parts[0]) - 1, int(parts[1]) - 1
                    lam, sig = int(parts[2]) - 1, int(parts[3]) - 1
                    val      = float(parts[4])
                    ERI[mu,nu,lam,sig] = val
                    ERI[mu,nu,sig,lam] = val
                    ERI[nu,mu,lam,sig] = val
                    ERI[nu,mu,sig,lam] = val
                    ERI[lam,sig,mu,nu] = val
                    ERI[lam,sig,nu,mu] = val
                    ERI[sig,lam,mu,nu] = val
                    ERI[sig,lam,nu,mu] = val
                    collected += 1
                k += 1
            i = k

        # Section E. Derivatives of overlap (eq. 61)
        elif "derivatives of overlap" in line:
            n = int(lines[i + 1])
            collected = 0
            k = i + 2
            while collected < n and k < len(lines):
                parts = lines[k].split()
                if len(parts) == 5 and parts[0].lstrip('-').isdigit():
                    mu, nu = int(parts[0]) - 1, int(parts[1]) - 1
                    v = np.array([float(parts[2]),
                                  float(parts[3]),
                                  float(parts[4])])
                    a_mu = atom_ind[mu] # gives the atom index for which mu is centered
                    a_nu = atom_ind[nu]
                    dS[mu, nu, a_mu, :] =  v # the : means x (parts[2]), y (parts[3]) and z (parts[4]) at the same time
                    dS[nu, mu, a_mu, :] =  v
                    dS[mu, nu, a_nu, :] = -v # eq 61 shows that vlaue is -v bc translation
                    dS[nu, mu, a_nu, :] = -v
                    collected += 1
                k += 1
            i = k

        # Section F. Derivatives of kinetic (eq. 62)
        elif "derivatives of kinetic" in line:
            n = int(lines[i + 1])
            collected = 0
            k = i + 2
            while collected < n and k < len(lines):
                parts = lines[k].split()
                if len(parts) == 5 and parts[0].lstrip('-').isdigit():
                    mu, nu = int(parts[0]) - 1, int(parts[1]) - 1
                    v = np.array([float(parts[2]),
                                  float(parts[3]),
                                  float(parts[4])])
                    a_mu = atom_ind[mu]
                    a_nu = atom_ind[nu]
                    dT[mu, nu, a_mu, :] =  v
                    dT[nu, mu, a_mu, :] =  v
                    dT[mu, nu, a_nu, :] = -v
                    dT[nu, mu, a_nu, :] = -v
                    collected += 1
                k += 1
            i = k

        # Section G. Derivatives of nuclear attraction (eq. 65/66)
        elif "derivatives of nucleus" in line:
            n = int(lines[i + 1])
            collected = 0
            k = i + 2
            while collected < n and k < len(lines):
                parts = lines[k].split()
                if len(parts) == 6 and parts[0].lstrip('-').isdigit():
                    mu, nu = int(parts[0]) - 1, int(parts[1]) - 1
                    atom   = int(parts[2]) - 1
                    v = np.array([float(parts[3]),
                                  float(parts[4]),
                                  float(parts[5])])
                    dV[mu, nu, atom, :] = v
                    dV[nu, mu, atom, :] = v
                    collected += 1
                k += 1
            i = k

        # Section H. Derivatives of two-electron integrals (eq. 68)
        elif "derivatives of two-electron" in line:
            n = int(lines[i + 1])
            collected = 0
            k = i + 2
            while collected < n and k < len(lines):
                parts = lines[k].split()
                if len(parts) == 8 and parts[0].lstrip('-').isdigit():
                    mu, nu   = int(parts[0]) - 1, int(parts[1]) - 1
                    lam, sig = int(parts[2]) - 1, int(parts[3]) - 1
                    atom     = int(parts[4]) - 1
                    v = np.array([float(parts[5]),
                                  float(parts[6]),
                                  float(parts[7])])
                    
                    dERI[mu,nu,lam,sig,atom,:] = v
                    dERI[mu,nu,sig,lam,atom,:] = v
                    dERI[nu,mu,lam,sig,atom,:] = v
                    dERI[nu,mu,sig,lam,atom,:] = v
                    dERI[lam,sig,mu,nu,atom,:] = v
                    dERI[lam,sig,nu,mu,atom,:] = v
                    dERI[sig,lam,mu,nu,atom,:] = v
                    dERI[sig,lam,nu,mu,atom,:] = v
                        
                    collected += 1
                k += 1
            i = k

        else: # this corresponds to the last "if". If we got nested "if" instead of "elif", only activates when the last "if" fails
            i += 1

    # Store and verify
    mol['S']    = S
    mol['T']    = T
    mol['V']    = V
    mol['ERI']  = ERI
    mol['dS']   = dS
    mol['dT']   = dT
    mol['dV']   = dV
    mol['dERI'] = dERI

    print(f"[read_extended_input] {filename}")
    print(f"  natoms     = {natoms}")
    print(f"  n_basis    = {nb}")
    print(f"  n_electrons= {mol['n_electrons']}")
    print(f"  V_NN       = {mol['v_nn']:.10f}")
    print(f"  trace(S)   = {np.trace(S):.6f}  (expected {nb})") # since bf are normalized
    print(f"  ERI min    = {ERI.min():.10f}")
    print(f"  ERI max    = {ERI.max():.10f}")
    return mol


def read_input(filename):

    lines = []
    with open(filename, 'r') as f:
        for line in f:
            clean = line.strip()
            if clean:
                lines.append(clean)

    mol = {}

    # Scalar quantities 
    for i, line in enumerate(lines):
        if "number of atoms" in line.lower():
            mol['natoms'] = int(lines[i + 1])
        if "overall charge" in line.lower():
            mol['charge'] = int(lines[i + 1])
        if "number of basis funcs" in line.lower():
            mol['n_basis'] = int(lines[i + 1])

    natoms = mol['natoms']
    nb     = mol['n_basis']

    # Atom block 
    atom_symbols   = []
    atomic_numbers = []
    coords         = []

    for i, line in enumerate(lines):
        if "atom labels" in line.lower():
            for k in range(natoms):
                parts = lines[i + 1 + k].split()
                atom_symbols.append(parts[0])
                atomic_numbers.append(int(parts[1]))
                coords.append([float(parts[2]),
                               float(parts[3]),
                               float(parts[4])])
            break

    mol['atom_symbols']   = atom_symbols
    mol['atomic_numbers'] = atomic_numbers
    mol['coords']         = np.array(coords) * ANGSTROM_TO_BOHR
    mol['n_electrons']    = sum(atomic_numbers) - mol['charge']
    mol['v_nn']           = nuclear_repulsion_energy(mol['coords'], atomic_numbers)


    basis    = []
    atom_ind = []

    for i, line in enumerate(lines):
        if "basis set" in line.lower():
            j = i + 1
            while len(basis) < nb:
                parts = lines[j].split()
                
                if len(parts) == 3 and parts[0].isdigit():
                    a = int(parts[2]) - 1
                    atom_ind.append(a)
                    j += 1
                    nprim = int(lines[j])
                    j += 1
                    zeta = []
                    djk  = []
                    for _ in range(nprim):
                        ep = lines[j].split()
                        zeta.append(float(ep[0]))
                        djk.append(float(ep[1]))
                        j += 1
                    basis.append({
                        'atom_ind': a,
                        'center':   mol['coords'][a],
                        'zeta':     zeta,
                        'djk':      djk,
                    })
                else:
                    j += 1
            break

    mol['atom_ind'] = atom_ind
    mol['basis']    = basis

    print(f"[read_input] {filename}")
    print(f"  natoms     = {natoms}")
    print(f"  n_basis    = {nb}")
    print(f"  n_electrons= {mol['n_electrons']}")
    print(f"  V_NN       = {mol['v_nn']:.10f}")

    return mol