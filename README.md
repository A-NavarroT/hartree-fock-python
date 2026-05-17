# Restricted Hartree-Fock (RHF) from Scratch

A ground-up implementation of the **closed-shell Restricted Hartree-Fock** method in pure Python/NumPy, including analytic energy gradients. Built as part of a Master's-level computational chemistry course.

---

## What is Hartree-Fock?

The Hartree-Fock (HF) method is the cornerstone of ab initio quantum chemistry. It approximates the many-electron wavefunction as a single Slater determinant and solves the resulting **Roothan-Hall equations** self-consistently:

$$\mathbf{F}\mathbf{C} = \mathbf{S}\mathbf{C}\boldsymbol{\varepsilon}$$

where $\mathbf{F}$ is the Fock matrix, $\mathbf{C}$ the MO coefficient matrix, $\mathbf{S}$ the overlap matrix, and $\boldsymbol{\varepsilon}$ the diagonal matrix of orbital energies.

### Key equations

**Fock matrix**:

$$F_{\mu\nu} = H^{\text{core}}_{\mu\nu} + \sum_{\lambda\sigma} P_{\lambda\sigma} \left[ (\mu\nu|\lambda\sigma) - \frac{1}{2}(\mu\lambda|\nu\sigma) \right]$$

**Density matrix**:

$$P_{\mu\nu} = 2\sum_{a}^{\text{occ}} C_{\mu a}\, C_{\nu a}$$

**Electronic energy**:

$$E_{\text{elec}} = \frac{1}{2}\sum_{\mu\nu} P_{\mu\nu}\left(H^{\text{core}}_{\mu\nu} + F_{\mu\nu}\right)$$

**Total energy**:

$$E_{\text{tot}} = E_{\text{elec}} + V_{NN}$$

**Analytic energy gradient** with respect to nuclear coordinate $R_{Ac}$:

$$\frac{\partial E}{\partial R_{Ac}} = \sum_{\mu\nu} P_{\mu\nu}\left(\frac{\partial T_{\mu\nu}}{\partial R_{Ac}} + \frac{\partial V_{\mu\nu}}{\partial R_{Ac}}\right) - \sum_{\mu\nu} Q_{\mu\nu}\frac{\partial S_{\mu\nu}}{\partial R_{Ac}} + \frac{1}{2}\sum_{\mu\nu\lambda\sigma} P_{\mu\nu}P_{\lambda\sigma}\frac{\partial(\mu\nu|\lambda\sigma)}{\partial R_{Ac}} + \frac{\partial V_{NN}}{\partial R_{Ac}}$$

where the **energy-weighted density matrix** is $Q_{\mu\nu} = 2\sum_a^{\text{occ}} \varepsilon_a C_{\mu a} C_{\nu a}$.

Integrals over contracted Gaussian basis functions are evaluated analytically using the **Boys function** $F_0(x)$:

$$F_0(x) = \frac{1}{2}\sqrt{\frac{\pi}{x}}\,\text{erf}(\sqrt{x})$$

---

## Features

- Full RHF SCF loop with symmetric orthogonalisation ($\mathbf{S}^{-1/2}$)
- On-the-fly computation of one- and two-electron integrals (S, T, V, ERI) over s-type contracted Gaussians
- Alternatively, reads precomputed integrals from extended input files
- Analytic nuclear-coordinate energy gradient from precomputed derivative integrals
- Validated against reference outputs for H₂, H₄, HeH⁺, H₂He₂, He₈, Li₂H₂, Li₄H₄ (STO-3G and 6-31G basis sets)

---

## Installation

Python 3.8+ and two standard scientific libraries are required:

```bash
pip install -r requirements.txt
```

---

## Usage

```bash
# SCF only — integrals computed at runtime from geometry + basis set
python main.py inputs/h2.input

# SCF only — integrals read from file (faster)
python main.py inputs/h2_extended.input

# SCF + analytic energy gradient (requires *_extended.input)
python main.py inputs/h2_extended.input --gradient
```

### Example output (H₂, STO-3G)

```
============================================================
  RHF RESULTS
============================================================
  Electronic energy  :      -1.8310489973  Hartree
  Nuclear repulsion  :       0.7143320881  Hartree
  Total energy       :      -1.1167169092  Hartree

  Orbital energies (Hartree):
      1        -0.578435
      2         0.670095

  Orbital coefficient matrix C  (columns = orbitals):
      1     0.548929    0.548929
      2    -1.211520    1.211520
============================================================
```

---

## Input file format

Two formats are supported:

| Format | Contents | Integrals |
|--------|----------|-----------|
| `*.input` | Geometry (Å) + contracted Gaussian basis set | Computed at runtime |
| `*_extended.input` | Same as above + sections A–H with precomputed integrals and their nuclear-coordinate derivatives | Read directly |

Coordinates in input files are in **Ångström** and are converted to **atomic units (Bohr)** internally.

---

## Project structure

```
hartree_fock/
├── main.py           # Entry point and result printing
├── input_reader.py   # Parses *.input and *_extended.input → mol dict
├── integrals.py      # Computes S, T, V, ERI from Gaussian primitives
├── boys.py           # Boys function F0(x) via scipy.special.erf
├── fock_matrix.py    # Density matrix P, Fock matrix F, energy, Q matrix
├── scf.py            # SCF loop and S^{-1/2} orthogonaliser
├── gradient.py       # Analytic energy gradient ∂E/∂R_A
├── inputs/           # Input files (*.input and *_extended.input)
├── outputs/          # Reference outputs for validation
└── debug/            # Detailed debug outputs
```

---

## Tested systems

| Molecule | Basis | E_tot (Hartree) |
|----------|-------|-----------------|
| H₂ | STO-3G | −1.1167169092 |
| H₄ | STO-3G | −2.0356799 |
| HeH⁺ | STO-3G | −2.8418365 |
| H₂ | 6-31G | −1.1268188 |
| H₄ | 6-31G | −2.0452827 |
| Li₂H₂ | STO-3G | −16.8747 |
| Li₄H₄ | STO-3G | −33.7247 |
