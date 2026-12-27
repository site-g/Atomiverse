"""Standalone PW bindings share providers, result types and Frame units."""

import molpy
import numpy as np
import pytest

from atomiverse._binding import _cpp, extension_available

pytestmark = pytest.mark.skipif(
    not extension_available() or not hasattr(_cpp, "CudaPW"),
    reason="requires PW and CUDA",
)


def test_cuda_pw_smearing():
    from atomiverse.pw import CudaPW, GthPseudopotential

    solver = CudaPW(potentials=[GthPseudopotential(1, "GTH-PBE-q1")],
                    ecut_ry=6., k_mesh=1)
    solver.smearing = "methfessel_paxton"
    assert solver.smearing == "methfessel_paxton"
    with pytest.raises(ValueError, match="unknown smearing"):
        solver.smearing = "typo"


@pytest.mark.parametrize(("mesh", "filling"), [
    (1, "methfessel_paxton"), (1, "none"), (1, "gaussian"), (2, "fermi_dirac"),
])
def test_cuda_pw_run_and_derivatives(mesh, filling):
    from atomiverse.pw import CudaPW, GthPseudopotential, PW, PWResult

    potential = GthPseudopotential(14, "GTH-PBE-q4")
    values = []
    for method in (PW, CudaPW):
        frame = molpy.Frame()
        frame.meta["units_style"] = "electronic"
        # Fixed occupations need an insulating gap. Use the QE primitive
        # cell from resident-multik for that branch.
        fixed = filling == "none"
        frame.box = (molpy.Box(molpy.core.Cell.matrix(
            [[0., 2.715, 2.715], [2.715, 0., 2.715], [2.715, 2.715, 0.]]
        )) if fixed else molpy.Box.cube(6.))
        atoms = molpy.Block()
        end_point = (3.38, 3.32, 3.36) if fixed else (3.8, 3.2, 3.0)
        for axis, end in zip("xyz", end_point):
            atoms.insert(axis, np.array([2., end]))
        atoms.insert("atomic_number", np.full(2, 14, dtype=np.uint32))
        atoms.insert("mass", np.full(2, 28.0855))
        frame["atoms"] = atoms
        solver = method(potentials=[potential], ecut_ry=12., k_mesh=mesh, xc="PBE")
        solver.smearing = filling
        solver.extra_bands = 2
        solver.max_iter = 200
        solver.mix_beta = .2
        solver.tol = 1e-11 if fixed else 1e-13
        result = solver.run(frame)
        assert isinstance(result, PWResult) and result.converged
        energy = result.energy
        forces = solver.forces(frame)
        stress = solver.stress(frame)
        assert solver.last_result.converged
        assert forces.shape == (2, 3) and stress.shape == (6,)
        assert solver.last_result.energy == pytest.approx(energy, rel=1e-9, abs=0)
        values.append(np.r_[energy, forces.ravel(), stress])
    np.testing.assert_allclose(values[1], values[0], rtol=1e-9, atol=0)


def test_cuda_pw_fixed_triplet():
    from atomiverse.pw import CudaPW, GthPseudopotential, PW

    # Fixed triplet in regressions/pw/empty-spin/pins/lsda-gamma.
    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box(molpy.core.Cell.matrix(
        [[4.21, .3, .2], [0., 4., .1], [0., 0., 3.8]]
    ))
    atoms = molpy.Block()
    for axis, pair in zip("xyz", ((1.2, 2.8), (1.1, 1.9), (1., 1.6))):
        atoms.insert(axis, np.array(pair))
    atoms.insert("atomic_number", np.ones(2, dtype=np.uint32))
    atoms.insert("mass", np.full(2, 1.008))
    frame["atoms"] = atoms
    potential = GthPseudopotential(1, "GTH-PBE-q1")
    values = []
    for method in (PW, CudaPW):
        solver = method(potentials=[potential], ecut_ry=6., k_mesh=1, xc="LSDA")
        solver.spin_polarized = True
        solver.multiplicity = 3
        solver.fft_grid = (72, 72, 72)
        solver.mix_beta = .35
        solver.max_iter = 250
        solver.tol = 1e-9
        forces = solver.forces(frame)
        stress = solver.stress(frame)
        result = solver.last_result
        assert result.converged and result.magnetization == 2.
        values.append(np.r_[result.energy, forces.ravel(), stress])
    np.testing.assert_allclose(values[1], values[0], rtol=1e-9, atol=0)


def test_cuda_pw_single_ion_translation():
    from atomiverse.pw import CudaPW, GthPseudopotential, PW

    frame = molpy.Frame()
    frame.meta["units_style"] = "electronic"
    frame.box = molpy.Box(molpy.core.Cell.matrix(
        [[4.21, .3, .2], [0., 4., .1], [0., 0., 3.8]]
    ))
    atoms = molpy.Block()
    for axis, position in zip("xyz", (1.2, 1.1, 1.)):
        atoms.insert(axis, np.array([position]))
    atoms.insert("atomic_number", np.ones(1, dtype=np.uint32))
    atoms.insert("mass", np.full(1, 1.008))
    frame["atoms"] = atoms
    stresses = []
    for method in (PW, CudaPW):
        solver = method(potentials=[GthPseudopotential(1, "GTH-PBE-q1")],
                        ecut_ry=6., k_mesh=1, xc="LSDA")
        solver.spin_polarized = True
        solver.multiplicity = 2
        solver.smearing = "gaussian"
        solver.degauss = .002
        solver.extra_bands = 3
        solver.fft_grid = (72, 72, 72)
        solver.mix_beta = .35
        solver.max_iter = 250
        solver.tol = 1e-13
        np.testing.assert_array_equal(solver.forces(frame), np.zeros((1, 3)))
        stresses.append(solver.stress(frame))
        assert solver.last_result.converged
    np.testing.assert_allclose(stresses[1], stresses[0], rtol=1e-9, atol=0)
