from pyscf import gto, scf

mol = gto.M(
    atom='''
    O  0.000000000000  -0.143225816552   0.000000000000
    H  1.638036840407   1.136548822547  -0.000000000000
    H -1.638036840407   1.136548822547  -0.000000000000

    ''',
    basis='sto-3g',
    unit='Angstrom',
    verbose=4,
)

mf = scf.RHF(mol)
mf.conv_tol = 1e-10
mf.conv_tol_grad = 1e-8
e_tot = mf.kernel()   
print("E(HF) =", e_tot, "Hartree")
print("MO energies:", mf.mo_energy)
print("MO coeffs shape:", mf.mo_coeff.shape)
print("Density matrix shape:", mf.make_rdm1().shape)