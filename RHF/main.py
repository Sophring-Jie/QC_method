import numpy as np
from pyscf import gto

class Molecule():
    def __init__(self):
        self.atm_chgs = None
        self.atm_coords = None
        self.natm = None
        self.spin = 1
        self.chg = 0
        self.mol = None

    def read_geo(self, file_path : str):
        with open(file_path, "r") as f:
            dat = np.array([line.split() for line in f.readlines()][1:])
            self.atm_chgs = np.array(dat[:, 0], dtype = float).astype(int)
            self.atm_coords = np.array(dat[:, 1:4], dtype = float)
            self.natm = self.atm_chgs.shape[0]

    def build(self, basis : str, verbose = 0):
        mol = gto.Mole()
        mol.unit = "Bohr"
        mol.atom = "\n".join([("{:3d} " + " ".join(["{:25.18f}"] * 3)).format(chg, *coord) for chg, coord in zip(self.atm_chgs, self.atm_coords)])
        mol.basis = basis
        mol.charge = self.chg
        mol.spin = 0
        mol.verbose = verbose
        self.mol = mol.build()

    def nuc_repulsion_ene(self, approach: str):
        def approach_pyscf():
            return self.mol.energy_nuc()

        def approach_direct():
            R = 1 / (np.linalg.norm(self.atm_coords[: , None, :] - self.atm_coords[None, :, :], axis = -1) + np.diag(np.ones(self.natm) * np.inf))
            return (0.5 * self.atm_chgs[:, None] * self.atm_chgs[None, :] * R).sum()
        if approach == "pyscf":
            return approach_pyscf()
        else:
            return approach_direct()

    def integral_overlap(self):
        return self.mol.intor("int1e_ovlp")

    def integral_kinetic(self):
        return self.mol.intor("int1e_kin")

    def integral_nuclear(self):
        return self.mol.intor("int1e_nuc")

    def integral_2e(self):
            return self.mol.intor("int2e")

    def get_hcore(self):
        return self.integral_kinetic() + self.integral_nuclear()

    def symmetrical_ortho_basis_unitary_matrix(self,threshold = 1e-4):
        eig, vec = np.linalg.eigh(self.integral_overlap())
        indice = eig > threshold
        eig = eig[indice]
        vec = vec[:, indice]
        return vec @ np.diag(eig**(-1/2)) @ vec.T

    def get_fock(self, dm : np.array):
        eri = self.integral_2e()
        J = np.einsum("ij,klij->kl", dm, eri)
        K = np.einsum("ij,kjli->kl", dm, eri)
        X = self.symmetrical_ortho_basis_unitary_matrix()
        return  X.T @ (self.get_hcore() + J - 0.5 * K ) @ X 

    def get_fock_ene(self, dm : np.array):
            eri = self.integral_2e()
            J = np.einsum("ij,klij->kl", dm, eri)
            K = np.einsum("ij,kjli->kl", dm, eri)
            return  self.get_hcore() + J - 0.5 * K 
    
    def solve_roothan(self, e_threshold = 1e-10, dm_threshold = 1e-8):
        dm_init = np.zeros((self.mol.nao_nr(), self.mol.nao_nr()))
        dm_old = dm_init
        E_old = 0
        cnt = 1
        while True:
            eig, vec = np.linalg.eigh(self.get_fock(dm = dm_old))
            vec = self.symmetrical_ortho_basis_unitary_matrix() @ vec
            nocc = self.mol.nelectron // 2
            Cocc = vec[:, :nocc]
            dm_new = 2.0 * Cocc @ Cocc.T
            E_elec = 0.5 * np.sum(dm_new * (self.get_fock_ene(dm = dm_new) + self.get_hcore()))
            E_tot  = E_elec + self.nuc_repulsion_ene("direct")
            d_dm = np.linalg.norm(dm_new - dm_old)
            d_e = E_tot - E_old
            print(f"iter {cnt:3d}   E = {E_tot:.10f}   d_dm = {d_dm:.3e}   d_e = {d_e:.3e}")
            cnt += 1 
            if d_dm < dm_threshold and d_e < e_threshold:
                break
            dm_old = dm_new
            E_old = E_tot
        return eig, vec


if __name__ == '__main__':
    sol_mole = Molecule()
    sol_mole.read_geo("input/h2o/STO-3G/geom.dat")
    sol_mole.build(basis="STO-3G")
    print("=== Coordinate ===")
    print(sol_mole.mol.atom_coords())
    print("=== Atomic Charges ===")
    print(sol_mole.mol.atom_charges())
    print("=== Basis Detail ===")
    print(sol_mole.mol._basis)
    print("=== Nuclear Repulsion Energy ===")
    print(sol_mole.nuc_repulsion_ene(approach = "direct"))
    print(sol_mole.nuc_repulsion_ene(approach = "pyscf"))
    print("=== Integral_1e ===")
    print("overlap : ", sol_mole.integral_overlap())
    print("kinetic : ", sol_mole.integral_kinetic())
    print("nuclear : ", sol_mole.integral_nuclear())
    print("=== Integral_2e ===")
    print(sol_mole.integral_2e())
    print("=== Hcore ===")
    print(sol_mole.get_hcore())
    print("=== Symmetrical orthogonalization basis unitary matrix ===")
    print(sol_mole.symmetrical_ortho_basis_unitary_matrix())
    print("=== Fock ===")
    print(sol_mole.get_fock(np.zeros((sol_mole.mol.nao_nr(), sol_mole.mol.nao_nr()))))
    print("=== Solve Roothan ===")
    print(sol_mole.solve_roothan())
