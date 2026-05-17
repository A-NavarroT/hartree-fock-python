import numpy as np
from scipy.special import erf as scipy_erf

ZERO_THR = 1.0e-10  # below this x is treated as zero to avoid 0/0


def boys_f0(x):
    # F0(x) = (1/2) * sqrt(pi/x) * erf(sqrt(x)) 
    if x < ZERO_THR:
        return 1.0
    return 0.5 * np.sqrt(np.pi / x) * scipy_erf(np.sqrt(x))  # eq. 52


def boys_f1(x):
    # F1(x) = (F0(x) - exp(-x)) / (2x) 
    if x < ZERO_THR:
        return 1.0 / 3.0
    return (boys_f0(x) - np.exp(-x)) / (2.0 * x)  # eq. 52
