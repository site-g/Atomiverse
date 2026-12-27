import json
import sys

import pytest

from benchmarks.periodic import mp1_stress


@pytest.mark.parametrize("mode, count", [("combined", 14), ("stress", 10), ("fd", 8)])
def test_read_measurement_requires_exact_component_count(tmp_path, mode, count):
    log = tmp_path / mode
    log.write_text("MP1 " + "0 " * count)
    with pytest.raises(ValueError, match="Incomplete"):
        mp1_stress.read_measurement(log, mode, 2)


@pytest.mark.parametrize("invalid", [{"converged": False}, {"engine": "Program PWSCF v.7.5 starts"},
                                     {"entropy_energy_ry": float("nan")}, {"forces_ry_bohr": []}])
def test_qe_reference_rejects_invalid_capture(invalid):
    pin = dict(case="synthetic", converged=True, engine="Program PWSCF v.7.6 starts",
               energy_ry=-2, entropy_energy_ry=0.01, forces_ry_bohr=[[0, 0, 0]],
               stress_voigt_ev_ang3=[0] * 6)
    with pytest.raises(ValueError, match="Invalid QE"):
        mp1_stress.qe_reference(pin | invalid, 1)


def test_compare_uses_signed_components_not_difference_of_absolute_errors():
    values = [9e-6, 0, 0] + [0.0015] * 6 + [9e-5] * 3
    assert mp1_stress.compare(values, "combined", 0, [0] * 6, [[0] * 3])["ok"]
    result = mp1_stress.compare(values, "combined", -9e-6, [-0.0015] * 6, [[-9e-5] * 3])
    assert not result["ok"]
    assert result["errors"]["energy"] == pytest.approx([1.8e-5])
    assert result["errors"]["stress"] == pytest.approx([0.003] * 6)
    assert result["errors"]["forces"] == pytest.approx([1.8e-4] * 3)


@pytest.mark.parametrize("lane", [0, *range(3, 12)])
@pytest.mark.parametrize("reference", [-0.001, 0.0])
def test_compare_twin_requires_relative_agreement_in_each_lane(lane, reference):
    cpu = [reference] * 12
    gpu = cpu.copy()
    gpu[lane] += 2e-12
    args = ("combined", cpu[0], cpu[3:9], [cpu[9:]])
    assert mp1_stress.compare(gpu, *args)["ok"]
    assert not mp1_stress.compare(gpu, *args, twin=True)["ok"]
    gpu[lane] = reference * (1 + 5e-10)
    assert mp1_stress.compare(gpu, *args, twin=True)["ok"]


def test_compare_rotated_twin_uses_already_rotated_cpu_components():
    values = [1, 0, 0, 2, 3, 1, 6, 4, 5, 8, 9, 7]
    assert mp1_stress.compare(values, "rotate", 1, [1, 2, 3, 4, 5, 6], [[7, 8, 9]])["ok"]
    assert mp1_stress.compare(values, "rotate", 1, values[3:9], [values[9:]], twin=True)["ok"]


def test_main_requires_both_cuda_strain_controls(tmp_path, monkeypatch, capsys):
    cpu, cuda = tmp_path / "cpu", tmp_path / "cuda"
    cpu.mkdir()
    cuda.mkdir()
    monkeypatch.setattr(sys, "argv", ["mp1_stress", str(cpu), "--cuda-logs", str(cuda)])
    assert mp1_stress.main() == 1
    rows = map(json.loads, capsys.readouterr().out.splitlines())
    missing = {row["case"] for row in rows if row["backend"] == "cuda"
               and row["mode"] == "fd" and not row["ok"] and ".fd" in row["error"]}
    assert missing == {"si2-rks-pbesol-full", "h3-uks-pbe-gamma"}


@pytest.mark.parametrize("samples", ["1 " * 11, "1 " * 12 + "nan", "1 " * 11 + "inf"])
def test_read_measurement_rejects_invalid_strained_energies(tmp_path, samples):
    log = tmp_path / "fd"
    log.write_text("MP1 " + "0 " * 9 + "\nSTRAIN_RY " + samples)
    with pytest.raises(ValueError, match="strain energies"):
        mp1_stress.read_measurement(log, "fd", 2)


def test_compare_fd_checks_both_energies_even_if_their_difference_is_unchanged():
    energies = [-2.] * 12
    values = [0.] * 9 + energies
    args = ("fd", energies, [0.] * 6, [])
    assert mp1_stress.compare(values, *args, twin=True)["ok"]
    values[-2:] = [-2.000000003] * 2
    assert not mp1_stress.compare(values, *args, twin=True)["ok"]
    values[-2:] = energies[-2:]
    values[8] = 1e-15
    assert not mp1_stress.compare(values, *args, twin=True)["ok"]


def test_public_fd_stress_is_independent_of_contracted_stress(tmp_path):
    log = tmp_path / "sample.fd"
    contracted = "MP1 " + "0 " * 9 + "\nSTRAIN_RY " + "1 " * 12
    log.write_text(contracted)
    with pytest.raises(ValueError):
        mp1_stress.read_measurement(log, "fd", 2, public_fd=True)
    log.write_text(contracted + "\nPUBLIC_FD 0 0 0 0 0 0.003")
    reference = ("fd", None, [0.] * 6, [])
    assert mp1_stress.compare(mp1_stress.read_measurement(log, "fd", 2), *reference)["ok"]
    public = mp1_stress.read_measurement(log, "fd", 2, public_fd=True)
    assert not mp1_stress.compare(public, *reference)["ok"]
