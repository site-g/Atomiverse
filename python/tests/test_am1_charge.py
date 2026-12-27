"""Molecular charge and spin at the public AM1 boundary."""

import molpy
import numpy as np
import pytest

from _domains import skip_module_unless

skip_module_unless("ATV_BUILD_SEMIEMPIRICAL")

import atomiverse as av
from atomiverse._binding import _cpp

DEVICES = ["cpu", "cuda"] if hasattr(_cpp, "_CudaAM1") else ["cpu"]


@pytest.fixture
def hydrogen():
    frame = molpy.Frame(
        {
            "atoms": {
                "atomic_number": np.ones(2, dtype=np.uint32),
                "mass": np.ones(2),
                "x": np.zeros(2),
                "y": np.zeros(2),
                "z": np.array([0.0, 0.74]),
            }
        }
    )
    frame.meta["units_style"] = "electronic"
    return frame


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("charge", [-1, 1])
def test_run_publishes_doublet_charge(hydrogen, charge, device):
    method = av.AM1(charge=charge, multiplicity=2, device=device)
    method.run(hydrogen)
    np.testing.assert_allclose(
        hydrogen["atoms"]["charge"], [charge / 2] * 2, atol=1e-10, rtol=0
    )
    with pytest.raises(AttributeError):
        method.charge = 0


@pytest.mark.parametrize(
    "charge,spin,message",
    [
        (1, 0, "multiplicity"),
        (2, 1, "capacity"),
        (-1, 4, "capacity"),
    ],
)
def test_run_rejects_invalid_occupations(hydrogen, charge, spin, message):
    with pytest.raises((ValueError, RuntimeError), match=message):
        av.AM1(charge=charge, multiplicity=spin, device="cpu").run(hydrogen)


@pytest.mark.parametrize("device", DEVICES)
def test_run_rejects_odd_singlet(hydrogen, device):
    method = av.AM1(charge=1, device=device)
    with pytest.raises((ValueError, RuntimeError), match="inconsistent"):
        method.run(hydrogen)
    assert not method.has_density()
