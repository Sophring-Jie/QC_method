from RHF import Molecule
import numpy as np
from scipy.linalg import eigh

from pyscf import fci

popcount = int.bit_count

#bit operation
def ctz(x):
    """Count trailing zeros."""
    return (x & -x).bit_length() - 1

def bits_to_list(bits):
    """Convert an integer to a list of indices of set bits."""
    list = []
    while bits:
        i = ctz(bits)
        list.append(i)
        bits &= bits - 1
    return list

def count_between(bits, p, q):
    """Count the number of set bits between positions p and q (exclusive)."""
    p, q = min(p, q), max(p, q)
    mask = ((1 << q - p - 1) - 1) << (p + 1)
    return popcount(bits & mask)

def sign(n):
    return 1 if n % 2 == 0 else -1

 #Slater-Condon rules

def get_excitation_indices(bits_i, bits_j):
    """Get the indices of occupied and virtual orbitals for a given excitation."""
    occ = bits_i & ~bits_j
    vir = ~bits_i & bits_j
    occ_list = bits_to_list(occ)
    virt_list = bits_to_list(vir)   
    return occ_list, virt_list

#diagonal elements
def hii(det_alpha, det_beta, h1e, h2e):
    H = 0.0

    #single electron integrals
    for i in bits_to_list(det_alpha):
        H += h1e[i, i]
    for j in bits_to_list(det_beta):
        H += h1e[j, j]

    #two electron integrals
    alpha_occ = bits_to_list(det_alpha)
    beta_occ = bits_to_list(det_beta)

    #alpha-alpha interation
    for i, p in enumerate(alpha_occ):
        for q in alpha_occ[i+1:]:
            H += h2e[p, p, q, q] - h2e[p, q, q, p]

    #beta-beta interaction
    for i, p in enumerate(beta_occ):
        for q in beta_occ[i+1:]:
            H += h2e[p, p, q, q] - h2e[p, q, q, p]

    #alpha-beta interaction
    for p in alpha_occ:
        for q in beta_occ:
            H += h2e[p, p, q, q]

    return H

#off-diagonal elements
#single excitation

def hij_single(det_alpha_i, det_beta_i, det_alpha_j, det_beta_j, h1e, h2e):
    occ_alpha, virt_alpha = get_excitation_indices(det_alpha_i, det_alpha_j)
    occ_beta, virt_beta = get_excitation_indices(det_beta_i, det_beta_j)

    if len(occ_alpha) + len(occ_beta) != 1:
        return 0.0

    if len(occ_alpha) == 1 :
        p = occ_alpha[0]
        q = virt_alpha[0]
        same_spin = det_alpha_i
        oppo_spin = det_beta_i
        sign_factor = sign(count_between(det_alpha_i, p, q))
    else:
        p = occ_beta[0]
        q = virt_beta[0]
        same_spin = det_beta_i
        oppo_spin = det_alpha_i
        sign_factor = sign(count_between(det_beta_i, p, q))

    H = h1e[p, q]
    bits = same_spin
    while bits:
        i = ctz(bits)
        H += h2e[p, q, i, i] - h2e[p, i, i, q]
        bits &= bits - 1

    bits = oppo_spin
    while bits:
        i = ctz(bits)
        H += h2e[p, q, i, i]
        bits &= bits - 1

    return H * sign_factor

#doubel excitation
def hij_double(det_alpha_i, det_beta_i, det_alpha_j, det_beta_j, h1e, h2e):
    occ_alpha, virt_alpha = get_excitation_indices(det_alpha_i, det_alpha_j)
    occ_beta, virt_beta = get_excitation_indices(det_beta_i, det_beta_j)

    if len(occ_alpha) + len(occ_beta) != 2:
        return 0.0

    if len(occ_alpha) == 2:
        p, r = occ_alpha
        q, s = virt_alpha
        det_mid = (det_alpha_i ^ (1 << p)) | (1 << q)
        sign_factor = sign(count_between(det_alpha_i, p, q) + count_between(det_mid, r, s))
        return sign_factor * (h2e[p, q, r, s] - h2e[p, s, r, q])
    elif len(occ_beta) == 2:
        p, r = occ_beta
        q, s = virt_beta
        det_mid = (det_beta_i ^ (1 << p)) | (1 << q)
        sign_factor = sign(count_between(det_beta_i, p, q) + count_between(det_mid, r, s))
        return sign_factor * (h2e[p, q, r, s] - h2e[p, s, r, q])
    elif len(occ_alpha) == 1 and len(occ_beta) == 1:
        p = occ_alpha[0]
        q = virt_alpha[0]
        r = occ_beta[0]
        s = virt_beta[0]
        sign_factor = sign(count_between(det_alpha_i, p, q) + count_between(det_beta_i, r, s))
        return sign_factor * h2e[p, q, r, s]

def hij(det_alpha_i, det_beta_i, det_alpha_j, det_beta_j, h1e, h2e):
    diff = popcount(det_alpha_i ^ det_alpha_j) + popcount(det_beta_i ^ det_beta_j)
    if diff == 0:
        return hii(det_alpha_i, det_beta_i, h1e, h2e)
    elif diff == 2: 
        return hij_single(det_alpha_i, det_beta_i, det_alpha_j, det_beta_j, h1e, h2e)
    elif diff == 4:
        return hij_double(det_alpha_i, det_beta_i, det_alpha_j, det_beta_j, h1e, h2e)
    else:
        return 0.0

from itertools import combinations, product


def enumerate_strings(n, k):
    for occ in combinations(range(n), k):
        yield sum(1 << p for p in occ)


if __name__ == "__main__":
    sol_mole = Molecule()
    sol_mole.read_geo("input/h2o/STO-3G/geom.dat")
    sol_mole.build(basis="STO-3G")

    hcore_ao = sol_mole.Hcore
    eri_ao = sol_mole.eri
    eig, C = sol_mole.solve_roothan()
    E_nn = sol_mole.nuc_repulsion_ene(approach="direct")

    h1e = C.T @ hcore_ao @ C

    norb = C.shape[1]                    # number of MOs
    nelec = sol_mole.mol.nelectron                # 10 electrons
    nalpha = nbeta = nelec // 2 
    h2e = np.einsum('up,vq,kr,ls,uvkl->pqrs', C, C, C, C, eri_ao, optimize=True)

    alpha_strings = sorted(enumerate_strings(norb, nalpha))
    beta_strings = sorted(enumerate_strings(norb, nbeta))

    determinants = list(product(alpha_strings, beta_strings))
    ndet = len(determinants)

    H = np.zeros((ndet, ndet))

    for i in range(ndet):
        a_i, b_i = determinants[i]
        H[i, i] = hii(a_i, b_i, h1e, h2e)  # diagonal
        for j in range(i + 1, ndet):
            a_j, b_j = determinants[j]
            val = hij(a_i, b_i, a_j, b_j, h1e, h2e)
            if abs(val) > 1e-14:
                H[i, j] = val
                H[j, i] = val  # Hermitian

    eigvals, eigvecs = eigh(H)
    E_fci_sc = eigvals[0] + E_nn

    print(f"Lowest 5 eigenvalues + E_nn (Hartree):")
    for i in range(min(5, len(eigvals))):
        print(f"  E[{i}] = {eigvals[i] + E_nn:.10f}")

    E_fci_ref, _ = fci.direct_spin1.kernel(
    h1e, h2e, norb, nelec, ecore=E_nn, verbose=0
    )

    print(f"PySCF FCI:              {E_fci_ref:.10f} Hartree")
