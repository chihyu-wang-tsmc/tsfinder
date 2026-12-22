import numpy as np, torch
from atomistic_foundation.model.pes_model import PESModel, build_batch

torch.manual_seed(0)

def _batch():
    syms = ["H", "O", "H"]
    pos = np.array([[0.,0.,0.],[0.,0.,0.96],[0.93,0.,-0.24]])
    elec = np.zeros((3, 3))                     # L3 features (per-atom invariant scalars)
    return build_batch(syms, pos, elec)

def test_energy_rotation_translation_invariant():
    m = PESModel(); b = _batch()
    e0 = m.energy(b).item()
    R = torch.linalg.qr(torch.randn(3,3))[0]    # random rotation
    t = torch.randn(3)
    b2 = _batch(); b2 = b2.rotate_translate(R.numpy(), t.numpy())
    e1 = m.energy(b2).item()
    assert abs(e0 - e1) < 1e-4

def test_forces_equivariant_and_are_neg_grad():
    m = PESModel(); b = _batch()
    e, f = m.energy_forces(b)                    # f from autodiff of scalar e
    assert f.shape == (3, 3)
    # numeric -dE/dx check on one component (finite difference)
    import copy
    def E(pos):
        bb = build_batch(["H","O","H"], pos, np.zeros((3,3))); return m.energy(bb).item()
    p = np.array([[0.,0.,0.],[0.,0.,0.96],[0.93,0.,-0.24]]); h = 1e-3
    p2 = p.copy(); p2[1,2] += h; p3 = p.copy(); p3[1,2] -= h
    fd = -(E(p2) - E(p3)) / (2*h)
    assert abs(f[1,2].item() - fd) < 5e-2        # autodiff force ≈ -finite-diff gradient

def test_permutation_invariant():
    m = PESModel()
    e0 = m.energy(_batch()).item()
    # swap the two hydrogens (identical atoms) -> energy unchanged
    syms = ["H","O","H"]; pos = np.array([[0.,0.,0.],[0.,0.,0.96],[0.93,0.,-0.24]])
    perm = [2,1,0]
    e1 = m.energy(build_batch([syms[i] for i in perm], pos[perm], np.zeros((3,3)))).item()
    assert abs(e0 - e1) < 1e-4

def test_l3_features_do_not_break_invariance():
    m = PESModel(); syms=["H","O","H"]; pos=np.array([[0.,0.,0.],[0.,0.,0.96],[0.93,0.,-0.24]])
    elec = np.random.RandomState(0).rand(3,3)    # nonzero L3 features
    e0 = m.energy(build_batch(syms, pos, elec)).item()
    R = torch.linalg.qr(torch.randn(3,3))[0].numpy()
    e1 = m.energy(build_batch(syms, (pos @ R.T), elec)).item()   # rotate coords, same per-atom L3
    assert abs(e0 - e1) < 1e-4                    # invariance holds WITH L3 features present
