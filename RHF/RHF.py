import numpy as np
from pyscf import gto


class Molecule:
    def __init__(self, charge=0, spin=0):
        self.atm_chgs = None
        self.atm_coords = None
        self.natm = 0
        self.chg = charge
        self.spin = spin  
        self.mol = None

        self.S = None
        self.T = None
        self.V = None
        self.Hcore = None
        self.eri = None
        self.X = None
        self.e_nuc = 0.0

    def read_geo(self, file_path: str):
        with open(file_path, "r") as f:
            dat = np.array([line.split() for line in f.readlines()][1:])
            self.atm_chgs = np.array(dat[:, 0], dtype = float).astype(int)
            self.atm_coords = np.array(dat[:, 1:4], dtype = float)
            self.natm = self.atm_chgs.shape[0]
        

    def build(self, basis: str, verbose=0):
        mol = gto.Mole()
        mol.unit = "Bohr"
        mol.atom = [
            [int(chg), coord.tolist()]
            for chg, coord in zip(self.atm_chgs, self.atm_coords)
        ]
        mol.basis = basis
        mol.charge = self.chg
        mol.spin = self.spin
        mol.verbose = verbose
        self.mol = mol.build()


        self.S = self.mol.intor("int1e_ovlp")
        self.T = self.mol.intor("int1e_kin")
        self.V = self.mol.intor("int1e_nuc")
        self.Hcore = self.T + self.V
        self.eri = self.mol.intor("int2e")
        self.X = self.calc_ortho_matrix()
        self.e_nuc = self.nuc_repulsion_ene(approach="direct")

    def nuc_repulsion_ene(self, approach="direct"):
        if approach == "pyscf":
            return self.mol.energy_nuc()

        diff = self.atm_coords[:, None, :] - self.atm_coords[None, :, :]
        dist = np.linalg.norm(diff, axis=-1)
        np.fill_diagonal(dist, np.inf)  
        return 0.5 * np.sum(self.atm_chgs[:, None] * self.atm_chgs[None, :] / dist)

    def calc_ortho_matrix(self, threshold=1e-4):
        eig, vec = np.linalg.eigh(self.S)
        idx = eig > threshold
        eig = eig[idx]
        vec = vec[:, idx]
        return vec @ np.diag(eig ** (-0.5)) @ vec.T

    def get_fock_ao(self, dm: np.ndarray):
        """计算 AO 基下的 Fock 矩阵: F = Hcore + J - 0.5 * K"""
        J = np.einsum("ij,klij->kl", dm, self.eri)
        K = np.einsum("ij,kjli->kl", dm, self.eri)
        return self.Hcore + J - 0.5 * K

    def get_fock_ortho(self, F_ao: np.ndarray):
        """将 AO 基下的 Fock 矩阵变换到正交基: F' = X^T F X"""
        return self.X.T @ F_ao @ self.X

    def solve_roothan(self, e_threshold=1e-10, dm_threshold=1e-8, max_iter=100):
        nao = self.mol.nao_nr()
        nocc = self.mol.nelectron // 2

        dm_old = np.zeros((nao, nao))
        F_ao = self.get_fock_ao(dm_old)  
        E_old = 0.0

        for cnt in range(1, max_iter + 1):
            F_ortho = self.get_fock_ortho(F_ao)
            eig, C_ortho = np.linalg.eigh(F_ortho)

            C = self.X @ C_ortho
            Cocc = C[:, :nocc]
            dm_new = 2.0 * Cocc @ Cocc.T

            F_ao = self.get_fock_ao(dm_new)
            E_elec = 0.5 * np.sum(dm_new * (self.Hcore + F_ao))
            E_tot = E_elec + self.e_nuc

            d_dm = np.linalg.norm(dm_new - dm_old)
            d_e = E_tot - E_old
            print(f"iter {cnt:3d}   E = {E_tot:.10f}   d_dm = {d_dm:.3e}   d_e = {d_e:.3e}")

            if d_dm < dm_threshold and abs(d_e) < e_threshold:
                print("SCF Converged!")
                return eig, C

            dm_old = dm_new
            E_old = E_tot

        print("Warning: SCF did not converge!")
        return eig, C


if __name__ == "__main__":
    sol_mole = Molecule()
    sol_mole.read_geo("input/h2o/STO-3G/geom.dat")
    sol_mole.build(basis="STO-3G")

    print("=== Nuclear Repulsion Energy ===")
    print("direct:", sol_mole.nuc_repulsion_ene(approach="direct"))
    print("pyscf :", sol_mole.nuc_repulsion_ene(approach="pyscf"))

    print("=== Hcore ===")
    print(sol_mole.Hcore)

    print("=== Orthogonalization Matrix X ===")
    print(sol_mole.X)

    print("=== Solve Roothan ===")
    eig, C = sol_mole.solve_roothan()
    print("Orbital energies:", eig)