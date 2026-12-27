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


def test_cuda_pw_run_and_derivatives():
    from atomiverse.pw import CudaPW, GthPseudopotential, PW, PWResult

    potential = GthPseudopotential(14, "GTH-PBE-q4")
    values = []
    for method in (PW, CudaPW):
        frame = molpy.Frame()
        frame.meta["units_style"] = "electronic"
        frame.box = molpy.Box.cube(6.)
        atoms = molpy.Block()
        for axis, end in zip("xyz", (3.8, 3.2, 3.0)):
            atoms.insert(axis, np.array([2., end]))
        atoms.insert("atomic_number", np.full(2, 14, dtype=np.uint32))
        atoms.insert("mass", np.full(2, 28.0855))
        frame["atoms"] = atoms
        solver = method(potentials=[potential], ecut_ry=12., k_mesh=1, xc="PBE")
        solver.smearing = "methfessel_paxton"
        solver.extra_bands = 2
        solver.max_iter = 200
        solver.mix_beta = .2
        solver.tol = 1e-9
        result = solver.run(frame)
        assert isinstance(result, PWResult) and result.converged
        forces = solver.forces(frame)
        stress = solver.stress(frame)
        assert solver.last_result.converged
        assert forces.shape == (2, 3) and stress.shape == (6,)
        values.append(np.r_[result.energy, forces.ravel(), stress])
    np.testing.assert_allclose(values[1], values[0], rtol=1e-9, atol=0)
