"""Periodic plane-wave DFT with immutable norm-conserving potentials.

Construct a physical provider once and share it between independent methods::

    from atomiverse.pw import PW, GthPseudopotential
    potential = GthPseudopotential(14, "GTH-PBE-q4")
    pw = PW(potentials=[potential], ecut_ry=15.0, k_mesh=2)
    result = pw.run(frame)
    forces = pw.forces(frame)

``UpfPseudopotential(path)`` reads a scalar NC UPF once and checks its element,
valence and physical channels. Both providers use the same PW operators.
Supply one provider for each atomic number in the frame. Provider order is
independent of atom order.
CudaPW is available with PW and CUDA enabled. It has the same standalone
calls and returns PWResult. Use scalar norm-conserving potentials and a
supported device functional such as PBE. USPP, PAW and spin-orbit potentials
are outside this interface.

Frame positions and forces use Angstrom and eV/Angstrom; PWResult energies use
Ry (``energy``) and Ha (``energy_ha``). ``run`` preserves force columns;
``forces`` overwrites them. ``stress`` returns mechanical stress in eV/A^3.
SCF controls remain writable on the method. Mount CPU PW with
``MD.set_evaluator(pw)`` to reuse the same electronic loop in dynamics.
The C++ public NC interface also supports independent third-party providers;
Python subclass callbacks are outside this implementation slice.
"""
from __future__ import annotations
from atomiverse._binding import _cpp, require_domain
require_domain(__name__, "pw")
PW = _cpp.PW
PWResult = _cpp.PWResult
NormConservingPotential = _cpp.NormConservingPotential
GthPseudopotential = _cpp.GthPseudopotential
UpfPseudopotential = _cpp.UpfPseudopotential
__all__ = ["PW", "PWResult", "NormConservingPotential", "GthPseudopotential", "UpfPseudopotential"]
if hasattr(_cpp, "CudaPW"):
    CudaPW = _cpp.CudaPW
    __all__.append("CudaPW")
