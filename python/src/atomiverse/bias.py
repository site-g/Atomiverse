"""Tag-based collective variables and sampling biases."""

from ._binding import _cpp, backend_type, require_domain

require_domain(__name__, "path")

__all__ = ["DistanceCV", "AngleCV", "DihedralCV", "HarmonicBias", "Metadynamics1D"]

DistanceCV = _cpp.DistanceCV
AngleCV = _cpp.AngleCV
DihedralCV = _cpp.DihedralCV
Metadynamics1D = _cpp.Metadynamics1D


class HarmonicBias(_cpp.HarmonicBias):
    """Restrain a tagged distance, angle or signed torsion on the driver's device.

    The window copies the CV. Use positive k in run energy per squared CV unit
    and center in length units or radians. Torsion differences are unwrapped.
    Read last_cv() and last_bias_energy() after Evaluate.run or MD.run.
    """

    def __new__(cls, cv, k, center, *, device="cpu"):
        if device == "cpu":
            return super().__new__(cls)
        return backend_type(device, "HarmonicBias", "_CudaHarmonicBias")(cv, k, center)

    def __init__(self, cv, k, center, *, device="cpu"):
        super().__init__(cv, k, center)
