"""Orthonormal real-valued transform matrices for GUP preconditioning."""
import numpy as np
import pywt
from scipy.fft import dct


def dft_real_matrix(L):
    """Orthonormal real DFT: rfft coefficients packed in frequency order [Re c_0, Re c_1, Im c_1, ..., Re c_{L/2}],
    with sqrt(2) scaling on bins that have a conjugate partner. Exactly orthogonal, L x L."""
    I = np.eye(L)
    C = np.fft.rfft(I, axis=0, norm="ortho")          # (L//2+1, L)
    rows = []
    for k in range(C.shape[0]):          # rows ordered by frequency: Re0, Re1, Im1, Re2, Im2, ..., Re(L/2)
        paired = not (k == 0 or (L % 2 == 0 and k == L // 2))
        rows.append((np.sqrt(2.0) if paired else 1.0) * C[k].real)
        if paired:
            rows.append(np.sqrt(2.0) * C[k].imag)
    return np.array(rows)


def dct_matrix(L):
    """Orthonormal DCT-II, L x L."""
    return dct(np.eye(L), type=2, norm="ortho", axis=0)


def dwt_matrix(L, wavelet="db4", level=3):
    """Orthonormal multilevel DWT with periodization, L x L (needs L divisible by 2**level)."""
    assert L % (2 ** level) == 0
    cols = []
    for i in range(L):
        e = np.zeros(L); e[i] = 1.0
        coeffs = pywt.wavedec(e, wavelet, mode="periodization", level=level)
        cols.append(np.concatenate(coeffs))
    return np.array(cols).T


def transform_matrices(L, wavelet="db4", level=3):
    return {"I": np.eye(L), "DFT": dft_real_matrix(L), "DCT": dct_matrix(L),
            "DWT": dwt_matrix(L, wavelet, level)}
