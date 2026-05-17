# How to use:
#    python main.py path_input
# Examples:
#    python main.py inputs/h2_extended.input 
#    python main.py inputs/h2_extended.input --gradient
#    python main.py inputs/h2.input 

import sys # System -> python interpreter = how to run the script, which py version is, etc
import os  # Operating System -> work w the paths (folder, files, etc) in the pc
import numpy as np # Maths

# Setting the courrent folder as the first one to search the modules
sys.path.insert(0, os.path.dirname(__file__))

# __file__ = variable w path of the courrent file (/home/usuario/hartree_fock/main.py)
# os.path.dirname(__file__) = variable w path of the directory in which is the courrent file (/home/usuario/hartree_fock)
# sys.path = list of directories in which py search the modules (scf,py, boys.py, etc)
# sys.path.insert(0, ...) = place the 2nd argument (/home/usuario/hartree_fock) in the first place (0) of the searchin list

from input_reader import read_extended_input, read_input
from integrals import compute_integrals
from scf import run_scf
from gradient import energy_gradient

# Why defining the following function and not just coding it directly?
# Bc only is executed if main() function is called explicitedly. If other module import main.py, nothing is directly executed 

def main():
    if len(sys.argv) < 2:
        print("The expected use is:python main.py path_of_input")
        print("Try with: python main.py inputs/h2.input")
        sys.exit(1)
        # sys.argv = list w what user wrote at the moment of the execution (python main inputs/h2.input)
            # sys.argv[0] = "main.py"
            # sys.argv[1] = "inputs/h2.input"
        # if the LENght of sys.argv is lower than 2 <=> no inp directory declared => error (sys.exit(1))
        
    filepath = sys.argv[1]
   
    compute_grad = '--gradient' in sys.argv
    
    # Reading input file
    # *_extended.input  -> integrals already precomputed in the file
    # *.input           -> geometry + basis set only; compute integrals here
    if '_extended' in filepath:
        data = read_extended_input(filepath)
    else:
        data = read_input(filepath)
        compute_integrals(data)

    # Run SCF
    result = run_scf(data)

    # Final results
    n_basis = data['n_basis']
    print("\n" + "=" * 60)
    print("  RHF RESULTS")
    print("=" * 60)
    print(f"  Electronic energy  : {result['E_elec']:20.10f}  Hartree")
    print(f"  Nuclear repulsion  : {data['v_nn']:20.10f}  Hartree")
    print(f"  Total energy       : {result['E_tot']:20.10f}  Hartree")
    # print(f"...") => Formated-string: a string in which it can be directly introduced a variable employing {}
    # {... :20.10f} => 20 character spaces (width) reserved for the number. 10 decimals. f -> fixed point (no scientific notation)
    # This format is easier to compare the energies, pointing out easily the decimal of the fluctuations
    
    print()
    print("  Orbital energies (Hartree):")
    for i, eps in enumerate(result['orbital_energies']):
        print(f"    {i+1:3d}   {eps:14.6f}")
        # orbital_energies = array w orbitals' energies, one energy per orbital (obv)
        # enumerate gives the index (i) and the i-th value of the array (eps)
        # {i+1:3d} => i+1 bc first i value is 0, orbs starting from 1. 3 character spaces (width) reserved. d is integer
        # {eps:14.6f} => eps value w 14 character spaces (width) reserved. 6 decimals. f -> fixed point (no scientific notation)
        
    print()
    print("  Orbital coefficient matrix C  (columns = orbitals):")
    C = result['C']
    for mu in range(n_basis):
        row = "  ".join(f"{C[mu, a]:10.6f}" for a in range(n_basis))
        print(f"    {mu+1:3d}   {row}")
        # mu is the base function index
        # "  ".join(...) build a string by pasting diff elements w a double space between them.
        # The elements are C[mu, a] for each "a" orbital. "mu" is the row and "a" the column
        # 4 spaces + 3 spaces for mu + 3 spaces + 10 spaces for C1 + 2 spaces + 10 spaces for C2
        
    print("=" * 60)

    # Gradient: only if --gradient flag is passed AND derivative integrals are available
    if compute_grad:
        if 'dS' in data:
            energy_gradient(data, result)
        else:
            print("\n[WARNING] --gradient requires an *_extended.input file (derivative integrals not available).")


if __name__ == "__main__":
    main()
    # __name__ is a variable automatically asigned by python
    # when is executed: python main.py => __name__ = __main__ => main() function is executed
    # This is to ensure that only main() is executed when main.py is directly executed in terminal as "python main.py"
