# CPU Python replays

Check [prerequisites](public-api-prerequisites.md) first. Use the [backend lookup](#backend-lookup)
at the product revision under test for CPU and CUDA state, scope and live rows. A C++ row
alone cannot establish Python coverage. Unless a row cites paired evidence, the Python replay covers CPU only.
Deferred Python work uses the ledger
key `cuda-<slug>`.

Use the product worktree as the working directory in the testbox job.
Use the item's CPU build with Python enabled and its existing domain flags.
Run the clients with `/opt/atv-venv/bin/python -B` and the matching extension
in `src/atomiverse` of a scratch copy of the entire `python/` tree. Put the copy's `src` and then
the main checkout's `.tack/deps/python` on PYTHONPATH. Check the import
paths before replay. For tests that resolve fixtures outside python/, use the product test paths with `-B -m pytest -p no:cacheprovider` and the staged package. Keep the oracle environment local to its own command. If the selection includes
the SQM monomer in `test_semiempirical.py`, link the product's `tools/sqm_oracle`
at `tools/sqm_oracle` beside the copied `python/` directory. The test resolves
the fixture relative to its own path. The [wheel smoke
check](../SKILL.md#launch) can load an older API.

## Landed on dev

Paths in the client column start at `regressions/` unless marked pytest.
For each slug, the last column is relative to
`/mdata/lijichen/molcrafts/atv-wt/.tack-autodev-evidence/atomiverse-capability/<slug>/final/`.
If archived, read the member from `<slug>.tar.gz`.

| Slug and catalogue ID | CPU entry point and client | Reference and evidence |
| --- | --- | --- |
| rhf-cis-python · `excited-states.rhf.cis` | After RHF convergence, call `TDA(rhf).run(k, channel)`. Pipe `scf/tddft/cis/cis.py` into the same directory's `check.py` with pipefail enabled. | PySCF 2.15.1, four spectra. See `commands.jsonl` and `drive2.log`. |
| hf-stability-python · `hf.stability` | `Stability(rhf).run()` after `rhf.run(frame)`. Run `scf/rhf/check_stability.py` for the real internal and external modes. | PySCF 2.15.1, five fixtures. See `results.jsonl`. |
| hf-spin-python · `hf.spin_square` | Read `UHF.spin_square()` or `UKS.spin_square()` after convergence. Run pytest `tests/test_scf.py::TestSpinSquare`. The diagnostic uses the cached determinant. | PySCF 2.15.1, eight pins. See `confirm-08b018217.jsonl`. |
| rks-tddft-python · `excited-states.rks-tddft` | Run `scf/tddft/rks-tddft.py` for `TDDFT(mf).run(n, channel)` after RKS. TDA changes the spectrum. | PySCF 2.15.1, PBE and B3LYP. See `confirm-0a4adaf6c.jsonl`. |
| selected-ci-python · `post-hf.selected-ci.energy` | `SelectedCI(rhf, select_cutoff=..., ci_coeff_cutoff=...).run(frame)`. Follow `scf/selected-ci/REFERENCE.md` to feed native `SCI` records from `check.cpp` to `replay.py` on stdin. | PySCF 2.15.1, 18 cases. See `confirm-f119b376.jsonl`. |
| [widom-python](#round-27-replays) · `sampling.widom.snapshot` | `Widom.sample(frame)` in `mc/metropolis/widom_snapshot.py`. Check exact attempt counts and the wrong-diameter control. | Analytic free volume, 500,000 trials. See `confirm-7cd19a805.jsonl`. |
| damped-coulomb-python · `forcefield.coulomb.dsf`, `forcefield.coulomb.wolf` | `PairCoulDSF` and `PairCoulWolf` through Evaluate and zero-step MD. Run `forcefield/damped-coulomb/replay.py` once per driver as in [round 19](#round-19-replays). Preserve its tag-based bond remapping after sorting. | LAMMPS 20250722, 68 cases. See `confirm.jsonl`. |
| charging-work-python · [electrode observables](../../../../docs/roadmap/electrodes.md) | See [round 34](#round-34-replays) for paired coverage and the current ID. Attach `ChargingWork(electrode_types, potential_V)` with `set_evaluator`. Run pytest `tests/test_charging_work.py` for Evaluate and MD. | MetalWalls equation (6), three energies. See `confirmed.jsonl`. |
| fr-cg-python · `optimization.fr-cg-python` | Use `Minimize.set_optimizer(CG(alpha, fixed_fletcher_reeves=True))` on a fixed cell. Run `minimizer/fr-cg/replay.py`. | OpenMM and analytic directions, ten records. See `confirm.jsonl`. |
| adc-ip-python · `excited-states.ip-adc2`, `excited-states.cvs-ip-adc2` | After `rhf.run(frame)`, use `ADC(rhf).ip_adc2(n)` or `cvs_ip_adc2(core_count, n)`. Run `scf/adc/ip_adc2.py`. The catalogue also covers native CUDA roots. | PySCF 2.15.1, six cases including 114 formaldehyde roots. See `compare.stdout` and `verify-pyscf.jsonl`. |
| efield-force-continuation · [Oscillating E-field](../../../../docs/roadmap/molecular-dynamics.md) | No dedicated catalogue ID. Attach `FixOscillatingEfield` with local `MD.set_evaluator`. Run pytest `tests/test_md_oscillating_efield.py`. Keep the driver and charged Frame across edits. The integrator sets the timestep. | LAMMPS 20250722 via `md/electric-fields/continuation.cpp`. See `confirm.jsonl`. The older CUDA replay covers native trajectories only. |
| wb97m-python · `dft.rks.energy`, `dft.rks.gradient`, `dft.uks.energy`, `dft.uks.gradient` | Set `xc="WB97M"` on molecular RKS or UKS and call `run(frame)` and `forces(frame)`. Select the `wb97m.def2tzvppd` rows in `benchmarks/scf/bench_rks.py` and `bench_uks.py` from the product root. Exclude VV10 and dispersion. | PySCF 2.15.1, water and peroxide with their cations. See `confirm-c0ee24d1a.jsonl`. |
| pimd · `md.pimd` | Run `path/pimd/check_harmonic.py` for `atomiverse.path.Pimd.run(frame, 2)`. Use equal masses and free or harmonic motion. | Four closed forms, 4,096 draws each. See `confirm.jsonl`. |
| resp · `resp` | Run `scf/properties/resp/replay.py` for `atomiverse.scf.RESPCharges.fit_potential`. Supply the archived ESP samples and match the hydrogen exemption. | AmberTools 26.0, six single-stage fits. See `confirm-a45d2d2c.jsonl`. |
| virtual-sites-force-order · `md.virtual-sites` | Run `md/virtual-sites-force-order/replay.py`. Register `VirtualSites` with `MD.set_observer`, the field with `on("post_force").add` and the wall as an observer. Check parent forces after redistribution. | LAMMPS 20250722 and virtual work in `confirm.jsonl`. See [round 29](#round-29-replays) for paired field and wall checks. |
| gb-obc2-python · `multiscale.gb-obc2` | From `multiscale/gb_obc2/`, run `python3 -B compare.py ./evaluate_python.py` with the staged interpreter first on PATH. The executable reads the comparator's stdin and uses `Evaluate(units="real").set_evaluator(gb)` with `GbObc2`. | OpenMM Reference, 13 systems and three energy channels in `confirm.jsonl`. See [round 21](#round-21-replays) for CUDA Python. |
| qeq-population · `multiscale.qeq-population` | Run `multiscale/qeq_population/check.py`. Set each force-field type with `QEq.set_type`, then call `run(frame, units="metal")` at fixed geometry. Check total charge and constrained energy. | Analytic pairs and LAMMPS 20250722 step zero in `confirm-2469ebdf2.jsonl`. |
| angle-charmm · `forcefield.angle-charmm` | Run `forcefield/angle-charmm/proof.py`. Pass radians and the Urey–Bradley spring and distance arrays to `atomiverse.potentials.angle.Charmm`. Use Evaluate and zero-step MD. | Nine LAMMPS 20250722 cases and the omitted-spring control in `confirm-7ff371f91.jsonl`. |
| phonon-python · `fd-phonons` | Run pytest `tests/test_phonon.py`. Set `path.qfrac` on `PhononDispersion`, then read `path.compute(phonon.run(frame), frame).frequencies_cm`. `response/phonons/analytic_chain.py` generates the reference only. | Carbon and alternating carbon–silicon spectra. See `public.command` for the comparison and `public.stdout` for results. |
| electrode-response-python · `electrodes.response` | From `md/electrode-observables/` with the staged interpreter first on PATH and pipefail enabled, run `python3 -B pin_electrode_response.py \| python3 -B check_electrode_response.py`. Attach `ConstPotBO` before `ElastanceObserver` and `ChargeChargeAutocorr` via `MD.set_observer`. | Closed forms for 27 records including truncated history in `accuracy.stdout`. |
| ipea-polar · `semiempirical.ipea` | Run `semiempirical/ipea-xtb/polar.py`. Set `frame.meta["units_style"] = "electronic"` and `method.with_forces = True` on `IPEA()` before `single_point(frame, method)`. | Eight xtb 6.8.0 records in `drive.log` and methane controls in `methane.log`. For timing, the seconds field after xtb's minutes omits whole minutes. Use elapsed process time. |
| ewald-2d-python · `longrange.ewald-2d` | Run `longrange/ewald-2d/ewald-2d.py`. Use `Ewald2D(alpha, cutoff, accuracy)` with a covering neighbor list on a neutral xy-periodic slab. Keep the MD cell fixed and z open. | Parry comparisons in `confirm.jsonl`. See [round 21](#round-21-replays) for CUDA Python. |
| wall-lj-python · `forcefield.wall.lj93`, `forcefield.wall.lj126` | Run `forcefield/wall-lj/replay_python.py`. Attach `FixWallLJ93` or `FixWallLJ126` via `set_evaluator` on Evaluate or MD. Read `wall.last_reaction` and six virials from `frame.meta["stress"]`. | LAMMPS 20250722, 41 cases per style including the cutoff control. See `capture.jsonl` and `verify.stdout`. |
| neb-python · `optimization.path.ci-neb` | Run `path/chain-of-states/replay_double_well.py`. Pass the end Frame to `atomiverse.path.NEB`, attach BondClass2 and call `band.run(start, budget)`. Inspect the last evaluated `band.images`. | Analytic ordinary and climbing projections and a six-image 1 eV barrier in `confirm-6781d59.jsonl`. The pin generator records the Python patch version. Report version differences separately and compare every physics field. |
| remd-python · `sampling.remd-python` | Run `path/replica-exchange/check_remd.py`. Call `atomiverse.Remd.run(frame, rounds)` with BondHarmonic. Each run starts fresh and writes the cold slot back by tag. | Analytic dimer probabilities, exchange counts and cold energy in `final.jsonl` and `verify.out`. |
| pw-lsda-mp1-tail-energy · [PW density boundary](../../../../docs/roadmap/dft.md) | Run pytest `tests/test_pw.py -k lsda_mp1_signed_minority_free_energy` for spin-polarized LSDA `PW.run(frame)` with first-order Methfessel–Paxton smearing. Stage `regressions/pw/empty-spin/pins` beside the copied Python tree at the same relative path. | QE 7.6 in `confirm.jsonl`. For the ten native cases, pass the compiled `probe.cpp` executable, each absolute pin path and a scratch log directory to `pw/empty-spin/check.py`. |
| ewald-proof · `longrange.ewald` | Run `longrange/ewald/replay.py` with CoulLong and KSpaceEwald on Evaluate. Retain the charged-cell background correction on the three diagonal reference virials. | 36 LAMMPS 20250722 pins in the comparison recorded by `confirm-12915fffa.jsonl`. The catalogue's CUDA implementation has separate replay requirements. |
| [bond-harmonic-coincident-zero-rest](#round-31-replays) · [Harmonic bond / angle](../../../../docs/roadmap/force-fields.md) | Run pytest `tests/test_evaluate_mirrors.py::test_harmonic_bond_force_and_virial`. Use `bond.Harmonic([0, 3], [0, rest])` in LJ units. At coincidence require zero force and virial and energy `3 * rest**2`. | Four original LAMMPS 20250722 pins through Evaluate and zero-step MD in `confirm-58f4b2c0a.jsonl`. Use the defective kernel at `38a4e74e3` for the historical control. The merge parent already contained the fix. |
| hf-ecp · `hf.ecp` | Run pytest `tests/test_scf.py::TestEcp`. Set `rhf.ecp = "def2-ECP"` before `rhf.run(frame)` with spherical def2-SVP. Read `rhf.electron_count` after the solve. | PySCF 2.15.1 energies and valence counts for I₂ (50) and AuH (20) in `verification.jsonl`. This comparison covers energy and counts only. |

At product revision `72c6ad65f`, the MP1 density boundary and harmonic
coincidence cases have no dedicated catalogue IDs. Use the linked roadmap
sections for scope. For concurrent replays, give each process its own
scratch package copy so another job cannot replace its loaded extension.

For live WB97M comparisons in one interpreter, use the adapter command in
the confirmation record with the current product and scratch paths. Append
the electronic oracle's Python 3.12 site-packages to PYTHONPATH. For that
command only, prepend its `lib` directory to LD_LIBRARY_PATH and preload
its `lib/libcrypto.so.3`. Python can find PySCF while its loader still
cannot find `libcint.so.6`.

The global benchmark CLI checks all catalogue mappings before running a
selected method. If it reports `pw.si2-rks.pw86pbe`, record that failure
separately. A direct replay above checks its observable only.

## Backend lookup

For **split-benchmarks-roadmap-toml**, dev reads one file per ID in
`benchmarks/roadmap/`. The [legacy catalogue](../../../../benchmarks/roadmap.toml)
in the verification checkout predates the split. In the product root, run
`python -B -m benchmarks catalog` with the benchmark dependencies available.
The command checks both directions of the row mapping and the chapter files.
Compare the returned capabilities by ID. Filename order can differ from ID
order when one ID prefixes another. A scratch copy of just the benchmark
package loses repository data dependencies. See
`split-benchmarks-roadmap-toml/verification.jsonl` under the evidence root.
This change has no separate CPU or CUDA workload.

From the product checkout, set `id` to the entry in the table and read
`git show "HEAD:benchmarks/roadmap/$id.toml"`. For local dev from the
verification worktree use `git show "dev:benchmarks/roadmap/$id.toml"`.
On revisions before the split, find that ID in `benchmarks/roadmap.toml`.
Check both `cpu` and `cuda`, their row lists when present, and the scope.
A live campaign and an archived replay can cover different inputs.
Where there is no dedicated ID, the linked roadmap chapter names the
capability. Read its row at the same product revision.

## Round 9 replays

These CPU entries landed by dev `1cfac1ed8`. Use the [same evidence root](#landed-on-dev)
and the staged interpreter above. Client paths start at `regressions/` unless
they start with `benchmarks/` or specify pytest. Use the adjacent `REFERENCE.md`
for pin generation. Keep generated inputs and standalone clients in item scratch.

| Slug and catalogue ID or chapter | Public call and replay | Reference and file under final/ |
| --- | --- | --- |
| uks-tda-python · `excited-states.uks-tda` | Run `scf/tddft/uks-tda.py`. Converge UKS before `UKSTDA(mf).run(5)`. Check the five lowest roots in order. | PySCF O₂ and H₂O⁺, `confirm.jsonl` |
| molpy-sorted-type-writeback · `multiscale.gb-obc2` | Run `multiscale/gb_obc2/repeated_evaluate.py` with GbObc2. Reuse the sorted Frame and compare types and connectivity by tag after each Evaluate call. | OpenMM Reference, `confirm.jsonl` |
| basin-hopping · `optimization.basin-hopping` | Run `minimizer/basin-hopping/replay.py`. Check rejected quenches and restoration of the best fixed-cell state after `BasinHopping.run`. | Analytic double well, `results.jsonl` |
| gw-exact-python · `excited-states.g0w0-spectral` | Run pytest `tests/test_hf_bindings.py -k cpu_g0w0`. Call `scf.G0W0(rhf).run()` after RHF convergence. Check occupied and virtual roots against `scf/green-function/`. | PySCF GWExact, `confirmation.jsonl` |
| fep-public · `sampling.fep.public` | Run `sampling/free-energy/fep_public.py`. Reverse the endpoints of `SoftCorePerturbation.run(frame, a, b)` and check tagged coordinates. | OpenMM Reference, `verify-results.jsonl` |
| brownian-proof · `md.brownian` | Run `md/brownian/check.py` with Brownian as the MD integrator. Keep a force source even for free diffusion, using zero FixEfield. | LAMMPS 20250722, `confirm-674eb5c5c.jsonl` |
| cbmc · `cbmc-growth`, `cbmc-endpoint` | Pass the regenerated OpenMM JSONL and the compiled trace executable to `mc/cbmc/replay.py`, in that order. Check terminal and bridge proposals with stationary branches. For bulk runs pass the compiled scores client and then `terminal` or `bridge` to `benchmarks/compare/cbmc-openmm/compare.py`. Omitting the mode selects bridge. | OpenMM Reference and Hastings ratios, `verify-replay.jsonl` |
| ri-mp2 · `post-hf.ri-mp2.energy` | Use `benchmarks/scf/bench_ri_mp2.py` via method `ri_mp2`. Set `rhf.ri = "JK"` with def2-universal-jkfit and call `scf.MP2(rhf).run(frame)`. Check both spin contributions and the frozen-core pins in `scf/ri-mp2/`. | PySCF DFRMP2, `live.jsonl` |
| bond-fene-expand · `forcefield.bond-fene-expand` | Run `benchmarks/compare/bond-fene-expand/replay.py` through Evaluate and MD. Keep WCA neighbors in the bulk case. | LAMMPS 20250722, `dimer.jsonl` |
| gaussian-coul-python · [Gaussian electrode charge](../../../../docs/roadmap/electrodes.md) | Pipe stdout from `pin_gaussian_coul.py cases.json` in the MetalWalls input directory into `md/constant-potential/gaussian-coul-python.py`. The pin interpreter needs mpmath. Check PairGaussianCoul with and without self energy. | Analytic E2, `run.out` |
| mtk-proof · [diagonal MTK and chains](../../../../docs/roadmap/molecular-dynamics.md) | Run `benchmarks/compare/lammps-units/mtk.py` and pytest `tests/test_md.py -k npt_chain_lengths_and_continuation`. Preserve both chain lengths across MD calls. | LAMMPS 20250722, `public.out` |
| gfn0-python · `semiempirical.gfn0` | Pass the five xTB case directories from `semiempirical/gfn0-xtb/REFERENCE.md` to `semiempirical/gfn0-xtb/public.py`. Reuse Evaluate after displacement. | xTB 6.8.0, `stdout.txt` |
| potential-profile-python · [Potential profile](../../../../docs/roadmap/electrodes.md) | Run pytest `tests/test_potential_profile.py`. Retain the MD observer through one stationary step and compare all bins in both unit styles. | Two-sheet solution in `md/electrode-observables/`, `confirm-e9b49453.jsonl` |
| identity-exchange · [Atom identity exchange](../../../../docs/roadmap/sampling.md) | Run `mc/metropolis/identity_exchange/identity_exchange.py` with AtomIdentityExchangeMove. Check equivalent terminals, image flags and rejected swaps. | OpenMM, `confirm.jsonl` |
| kmc-clock-proof · `sampling.kmc.clock` | Pass the sibling `pin.jsonl` to `mc/kmc-clock-proof/replay.py`. Use absolute rates with LinearKineticSolver. Normalizing preserves channel probabilities but changes waiting times. | Exponential clock and channel probabilities, `confirmation.jsonl` |
| angle-cosine-squared · `forcefield.angle-cosine-squared` | Run `forcefield/angle-cosine-squared/proof.py` through Evaluate and zero-step MD, including collinear geometries. | LAMMPS 20250722, `results.jsonl` |
| lbfgs-stationary-roundoff · [L-BFGS](../../../../docs/roadmap/optimization.md) | Run `minimizer/lbfgs-stationary-roundoff/replay.py`. Require force convergence at the stationary origin without moving the dimer. | Rational dimer, `confirm-b0abb29a.jsonl` |
| tip4p-cut-python · `forcefield.tip4p.cut` | Run `forcefield/tip4p-cut/replay.py`. Give Evaluate a NeighborList using `pair.neighbor_cutoff()` and preserve hydrogen tags. | LAMMPS 20250722, `confirm-543e61297.jsonl` |
| berendsen-proof · `md.berendsen` | Run `md/berendsen/replay.py` with BerendsenBarostat. Compare split and continuous cell histories in LJ and metal units. | LAMMPS 20250722, `verified-history.jsonl` |
| pw-berry-python · [PW Berry / MLWF](../../../../docs/roadmap/dft.md) | Run `pw/berry-phase/replay.py`. Check branch wrapping and ionic terms with insulating 0.01 displacements. Preserve the metallic 0.02 rejection cases. | QE 7.6, `confirm.jsonl` |
| verlet-proof · `md.velocity-verlet` | Run `md/nve/replay.py`. Check initial forces, both kicks and continuation across wrapped images by tag. | LAMMPS 20250722, `confirm-50bd8c869.jsonl` |
| conrot-local-proof · `mc-local-closure` | Pipe the compiled sibling `draws.cpp` client's stdout into `mc/metropolis/local_closure/replay.py`. Exercise ConRotMove and ParallelRotationMove on the reversible local branch. | Analytic Jacobians, `confirm.jsonl` |
| pw86pbe-python · `dft.rks.energy`, `dft.rks.gradient`, `dft.uks.energy`, `dft.uks.gradient` | Use molecular RKS and UKS with `xc="PW86PBE"` in `benchmarks/scf/dft.py`. Select the molecular rows containing `pw86pbe` and check energies and forces. | PySCF and LibXC, `head7-public.log` |

The KMC, stationary L-BFGS and local closure replays above check accuracy.
None implements `--benchmark`. A successful replay alone supplies no bulk timing.

## Round 10 Morse bonds

Dev `1d45afaa2` adds **bond-morse**. Use the [backend lookup](#backend-lookup)
with `forcefield.bond-morse` for the CPU and CUDA entries. The CPU replay at
`f9f385362` covers single-rank Python. The [radial Morse replay](morse.md)
covers `atomiverse.potentials.pair.Morse` and supplies no CUDA bond evidence.

From the product root, compare the regenerated LAMMPS 20250722 pins with
the archive, then run the public client with the staged Atomiverse package.
Use the LAMMPS interpreter only for pin generation.

```bash
set -eo pipefail
R=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")
L=$R/.tack/oracles/lammps
D=regressions/forcefield/bond-morse
(
  export LD_LIBRARY_PATH="$L/lib:${LD_LIBRARY_PATH:-}"
  "$L/bin/python" -B -c 'import lammps
sim = lammps.lammps(cmdargs=["-screen", "none", "-log", "none"])
assert sim.version() == 20250722 and sim.has_style("bond", "morse")
sim.close()'
  "$L/bin/python" -B tools/lammps_oracle/pin_bond_morse.py |
    cmp - "$D/lammps-20250722.jsonl"
)
/opt/atv-venv/bin/python -B "$D/proof.py"
```

Use `atomiverse.potentials.bond.Morse` with per-type depth, inverse length
and equilibrium distance. The client converts the deck's one-based bond
types and endpoints to zero-based type IDs and Frame rows. Check all seven
cases through both `Evaluate.run(frame)` and `MD.run(frame, 0)` for energy,
bond energy, tag-ordered forces and virial. Doubling the second depth must
fail the mixed case. See `bond-morse/final/replay.jsonl` and `replay.log`
under the [evidence root](#landed-on-dev).

## Round 11 replays

Use the [backend lookup](#backend-lookup) for each ID at the product revision
(checked on dev `c3e6f7f1b`). Read both backend fields and the applicable row
lists. These runs supply CPU evidence only. In particular, the HF clean run
does not qualify the separate CUDA rows. Evidence paths below start at the
[archive root](#landed-on-dev) under each slug, **before** `final/`.

Run from the product root with the staged Python above. For both Monte Carlo
clients set `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` and keep the same Frame
and sampler across calls.

| Slug and catalogue IDs | Public call and replay | Reference and evidence |
| --- | --- | --- |
| voronoi-volume-python · `electrodes.voronoi-volume-python` | Run pytest on the copied `tests/test_voronoi_volume.py`. Compare `VoronoiVolume().volumes(frame)` in input row order, including all six permutations of the unequal slabs. | FCC and slab volumes in `regressions/md/thomas-fermi/REFERENCE.md`, `verify-head21915.jsonl` |
| [electrode-charge-python](#round-27-replays) · `electrodes.charge` | In `regressions/md/electrode-observables/`, pipe `python -B pin_electrode_charge.py` into `python -B check_electrode_charge.py` with pipefail. Attach `ElectrodeChargeObserver(order)` via `MD.set_observer` and run one step. Check all of `obs.total_charges` separately from the three metadata slots. | Four fixed-charge sums, `verify-5a379b2e.jsonl` |
| hf-ghf-public · `hf.ghf.energy`, `hf.ghf.gradient` | Run the example in `docs/tutorial/methods/scf-ghf.md` and the five rows in `benchmarks/scf/bench_ghf.py`. After `scf.GHF.forces(frame)`, check the H₃ off-diagonal spin density. A collinear solution can converge too. | PySCF 2.15.1, `final/compare.jsonl` and `final/confirmation.jsonl` |
| hf-clean · `hf.rhf.energy`, `hf.rhf.gradient`, `hf.uhf.energy`, `hf.uhf.gradient` | Follow the receipt procedure in `benchmarks/scf/README.md` for `python -m benchmarks.scf.hf_clean --build-receipt "$E/receipt.json" --out "$E/results"`. Use the extension from that build. Keep both O₂ starts and both ZnH₂ basis conventions. | PySCF 2.15.1, `final/accept.jsonl` and `final/receipt.json` |
| npt-volume-proof · `mc-npt` | Run `python -B regressions/mc/metropolis/npt_volume.py` for `NptMC.run`, volume statistics and final energy. For bytewise pin regeneration match the archived Python version. The first replay used 3.12.3 against 3.12.16 and differed only in the version field. | Finite-N volume and width, `verify-68a134457-output` |
| gcmc-population-proof · `sampling.gcmc.population` | Run `python -B regressions/mc/metropolis/gcmc_population.py` for `GCMC.run`. At each activity the exchange chain must pass and the frozen population control must fail. | Mayer activity expansion, `verify-f9e3be7f9.jsonl` |
| se-bomd · `se-bomd` | Run `python -B -m regressions.semiempirical.dftb2.bomd` so the oracle inputs import from the checkout. Use `MD.set_evaluator` with `DFTB2(DftbSkSet.mio).predictor(1)`. Convert fs to ps for metal units and check split runs. | DFTB+ 26.1, 59 states in `verify-states.jsonl`, commands in `verify-commands.jsonl` |

## Branch handoffs

These checks describe the indicated CPU revisions only. Evidence paths
start at the slug directory above, outside `final/`.

- **ks-hessian-python** uses `dft.rks.hessian` and `dft.uks.hessian`.
  See [round 22](#round-22-replays) for the landed replay. The original run used the PySCF 2.15.1
  environment in `verifyf5.command` to run `python -m benchmarks.compare.ks_hessian --system water`
  and again with `--system o2_triplet`. See `verifyf5.jsonl`.

## Round 12 replays

Use the [backend lookup](#backend-lookup) for both CPU and CUDA at the product
revision. The IDs below select the split files on dev. For gravity and signed
MP1 use the named chapter rows. The last column identifies what was exercised
in this round. Evidence paths start at the [slug directory](#landed-on-dev)
itself, without `final/`.

Run each Python client with the staged interpreter above from the product
root. Paths start at `regressions/` unless they begin with `benchmarks/`.
Keep assertions enabled. Use HF for TDDFT and CCSD, and PW for both QE cases.

| Slug and catalogue ID | Public entry point and replay | Reference and evidence |
| --- | --- | --- |
| triclinic-relax-proof · `cell-triclinic` | Run `minimizer/triclinic-cell-relax/check.py`. Use `Minimize.set_optimizer(TriclinicCellRelax(...))`. Check both signs of all three shears at fixed fractional coordinates. | OpenMM and analytic derivatives, 25 checks in `verify-fddb12b38.jsonl`. |
| string-method-python · `optimization.path.fixed-image-simplified-string` | Run `path/chain-of-states/replay_string_muller_brown.py` for `StringMethod.run(start, end)`. This is a fixed string. The 21 images used all 80 updates without convergence. | Analytic Müller–Brown energies and shifted control in `verify-35a032a87.jsonl`. |
| electrode-conq-python · `electrodes.conq-python` | In a subshell with pipefail, change to `regressions/md/constant-charge` and run `python -B pin_conq.py \| python -B check_conq.py`. Register each target with `ConstPotBO.add_electrode_charge` and attach via `MD.set_observer`. | Gaussian closed forms, split and contiguous runs in `recheck-43f83d55.jsonl`. |
| uks-tddft-python · `excited-states.uks-tddft` | Run `scf/tddft/uks-tddft.py`. Converge triplet O₂ with UKS, then call `TDDFT(mf).run(5)` for full response. | PySCF 2.15.1, five roots and ground energy in `verify5f.log`. |
| pw-dfpt-gamma-python · `dft.pw.dfpt-gamma` | Run `response/dfpt/gamma_si.py` for `DfptPhonon.compute(pw, frame)` with fixed occupations at Γ. Check the Cartesian matrix and optical triplet separately. | QE 7.6 Si₂ in `recheck-e04bc6d5.jsonl`. |
| spring-self · `md.spring-self` | Run `benchmarks/compare/spring-self/replay.py`. Keep the same `FixSpringSelf` evaluator across Verlet runs. Compare unwrapped origins by tag after crossings and row reversal. | LAMMPS 20250722, 22 observations in `head-652e1666.jsonl`. |
| fire-trajectory-proof · `optimization.fire-python` | Run `minimizer/fire-quadratic/replay.py` for `Minimize.set_optimizer(FIRE(...))`. Check mixing, reset and early stops. [Native CUDA FIRE](public-replays.md#minimization) has separate evidence. | Analytic harmonic prefixes and stops in `4fb74dd5b/cpu.out`. |
| pw-gga-signed-minority · [Metallic smearing](../../../../docs/roadmap/dft.md) | Set `d=regressions/pw/empty-spin`. Run `python -B "$d/replay.py" "$d/pins/pbe-mp-atom-gamma-0.04/pin.json"` for `PW.run`, `forces` and `stress`. Pass one pin per invocation. Resolve absolute paths before changing directories for the native probe. | QE 7.6, 26 public replays using the commands in `verify-public.txt`. The separate native classification check still misses three 0.002 Ry tails. See `verify-28fbc5983.jsonl`. |
| rccsd-python · `post-hf.rccsd.energy` | Run `scf/coupled-cluster/ccsd-python.py` for `scf.CCSD(rhf, diis=diis).run(frame)`. The CUDA catalogue evidence comes from native `scf/coupled-cluster/ccsd-cuda.cpp`. | PySCF 2.15.1, Jacobi and DIIS in `verify-71eefe1d.jsonl`. |
| gravity · [Uniform gravity](../../../../docs/roadmap/molecular-dynamics.md) | Run `md/gravity/proof.py` with `MD.set_evaluator(FixGravity(...))`. Check stored-coordinate energy. Removing the sole force source triggers a driver build error before any numerical assertion. | LAMMPS 20250722, ten snapshots in `verify-beab6c2-1798349694.jsonl`. |
| gb-obc1 · `multiscale.gb-obc1` | Set `d=regressions/multiscale/gb_obc2` and run `python "$d/compare.py" "$d/evaluate_python.py" --model obc1` for Evaluate with GbObc1. Repeat with `GB_PERMUTE=1`. Omitting the model selects OBC-II. | OpenMM Reference, 14 pins in `verify-2ac72e6.jsonl`. |
| langevin-proof · `md.langevin` | Attach `FixLangevin` via `MD.set_thermostat` with Velocity Verlet. Run `benchmarks/compare/langevin/replay.py --device cpu` and repeat with `--device cuda` in the GPU job. Use `bulk.py` beside it for timing. Use the [separate ramp clients](#round-21-replays) for temperature ramps. | LAMMPS 20250722 and free diffusion. See `recheck-a49b1/replay.jsonl` for CPU, `recheck-a49b1/gpu.jsonl` for RTX 5090 and `recheck-a49b1/parity.jsonl` for both. |

## Round 14 replays

Use the [backend lookup](#backend-lookup) for each ID and the [round 12
table](#round-12-replays) for the other reverified clients. Run from the
product root with the staged Python environment. Client paths below start
at `regressions/`. Evidence paths start at the slug directory under
`/mdata/lijichen/molcrafts/atv-wt/.tack-autodev-evidence/atomiverse-capability/`.
The electronic clients require HF. The Python evidence covers CPU unless
a row identifies a separate device replay.

| Slug and catalogue ID | Public entry point and replay | Reference and evidence |
| --- | --- | --- |
| cpcm-python · `multiscale.cpcm` | Run `scf/solvation/cpcm.py` for `scf.CPCM("6-31G*", eps=78.4, radii_scale=1.2, tol=1e-10, max_iter=100).run(frame)`. Compare with gas and unit dielectric. Compare `e_solvent()` in Ha after conversion to kcal/mol. The Frame stores total energy in eV. | PySCF water solvation shift in `verify-0e3a7dfff-final.jsonl`. |
| angle-fourier · `forcefield.angle-fourier` | Run `forcefield/angle-fourier/proof.py`. Import `Fourier` from `atomiverse.potentials.angle`. Exercise both `Evaluate.run(frame)` and `MD.run(frame, 0)`. | Eleven LAMMPS 20250722 pins and two coefficient controls in `verify-5082f972.jsonl`. |
| polymer-pivot-proof · [Local polymer rotations, pivot, reptation](../../../../docs/roadmap/sampling.md) | Set `d=regressions/mc/polymer-pivot-proof` and run `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B "$d/replay.py" "$d/pin.jsonl"`. Attach `PivotMove` via `MC.set_mover`. Check rollback on rejection. | Analytic geometry and canonical acceptance in `verification-d7d7e7779.jsonl`. |
| joint-relax-proof · `cell-joint` | Set `d=regressions/minimizer/cell-relax`. With pipefail enabled run `ATV_LOG_LEVEL=warn OMP_NUM_THREADS=1 python -B "$d/replay.py" \| python -B "$d/check.py"` for CPU `Minimize.set_optimizer(JointIsotropicRelax(...))`. For CUDA compile `replay.cpp` as CUDA C++20 with `CELL_CUDA`. | OpenMM Reference and paired native checks in `verify-65c6e5f0b.jsonl`. The exact combined step reaches 2.53125. CUDA evidence covers C++ only. |
| rattle-proof · `md.rattle` | Run `dynamics/rattle/replay.py` for `MD.set_observer(FixRattle(...))`. Use `--paired` for the [current FP64 replay](#round-36-replays). Passing `--shake` changes the constraint. | LAMMPS 20250722 in `verify66/results.jsonl`. CPU matched all 526 states. The historical CUDA run matched 525 and missed off-manifold startup at zero steps (`cuda-rattle-startup`). |
| hf-x2c · `hf.x2c` | Use `scf.RHF("STO-3G", x2c=True)` with `run(frame)` and `forces(frame)`. Run pytest on the copied `tests/test_hf_bindings.py -k x2c`. Use the `x2c` method in `benchmarks/scf/bench_x2c.py` for the comparison. | Contracted PySCF with `xuncontract=False` in `review-2d513296c.jsonl`. Iodine ECP must be rejected. |
| rks-tda-python · `excited-states.rks-tda` | Run `scf/tddft/rks-tda.py` after staging HF. Converge RKS before `RKSTDA(mf).run(n, channel)`. Check the lowest benzene singlet as well as both methane channels. | Seven PySCF pin sets in `recheck-60cdc21a1.jsonl`. |

### Molecular KS campaign

For **ks-campaign**, look up `dft.rks.energy`, `dft.rks.gradient`,
`dft.uks.energy` and `dft.uks.gradient` separately. Check that MolCI imports
in the job interpreter before requesting snapshots. Use the attested extension
and the acceptance commands in `1bd722877/commands.txt` with fresh scratch
output paths. The CPU adapters in `benchmarks/scf/dft.py` exercise `run(frame)`
and `forces(frame)` against PySCF. See `1bd722877/one.jsonl` and
`1bd722877/attested.jsonl` for the one- and eight-thread checks.
The RTX 5090 replay in `1bd722877/v-device.jsonl` covers RKS LSDA/STO-3G
energy and diagnostics only. Accuracy passed. The 48-atom device run missed
the CPU speed target. See `1bd722877/v-summary.jsonl` for the profile.

## Round 15 replays

Use the [backend lookup](#backend-lookup) for each ID on the product branch.
The chapter links identify rows without a dedicated ID. The table records
which client produced the evidence. Read the last column relative to the
[slug directory](#landed-on-dev), without `final/`. For scripts importing
`tools` or `benchmarks`, append the product root to the staged PYTHONPATH.
Keep each job's extension copy private for the lifetime of its Python processes.

| Slug and catalogue ID | Public entry point and replay from product root | Evidence by backend |
| --- | --- | --- |
| dftb2-k-pin · `dftb2-k-pin` | Run `regressions/semiempirical/dftb2/dftb2_k.py`. Call `DFTB2.stress(frame)` explicitly for both meshes. | CPU Python, 24-atom water against DFTB+ 26.1 in `independent-eca5e65b8.jsonl`. The separate carbon energy discrepancy also occurred on dev. |
| gpw-periodic-python · `dft.gpw.periodic` | Run `regressions/gpw/pbe-family/python_rks.py` for `GpwDft.run(frame)` and `forces(frame)`. Use `--pin` only to regenerate CP2K observations. | CPU Python, three CP2K 2026.2 pins in `check-1ca30fa61/results.jsonl`. Native CUDA rows do not establish Python support. |
| pw-external-nc-cuda · [External scalar NC provider](../../../../docs/roadmap/dft.md) | Follow `examples/extensions/nc/README.md` with the full example and relocated installation. Run `nc-extension si2` and `lifecycle` on CPU and `nc-extension cuda` on device. Check rejection followed by retry. | C++ CPU and RTX 5090 against QE 7.6 in `verify-vx-9720612b9.jsonl`. Si₈ device trials exceeded the CPU deadline. The elapsed bounds are incomplete timings. |
| csvr-proof · [Bussi / CSVR](../../../../docs/roadmap/molecular-dynamics.md) | Run `OMP_NUM_THREADS=1 python -B -m benchmarks.compare.csvr.compare regressions/dynamics/csvr-equilibrium/equilibrium.jsonl` for CPU. Use [paired samples](#round-36-replays) for CUDA. Compare kinetic energy moments for both group choices. | LAMMPS 20250722 and canonical moments, CPU and RTX 5090 in `verify-b0ec0163.jsonl`. Enable component profiling before reading component step counts. |
| pppm-python · [ik PPPM](../../../../docs/roadmap/force-fields.md) | Build the `pppm-proof.cpp` witness per `regressions/longrange/pppm/REFERENCE.md`. With LAMMPS importable, pass the witness executable path to `regressions/longrange/pppm/replay.py`. The second positional argument selects [CUDA](#round-36-replays) and supplies the CPU records. | CPU and RTX 5090, 70 requests and four live snapshots in `verify-86463bef6.jsonl`. Match the two 5³ requests to effective 6³ pins. |
| anisotropic-relax-proof · `cell-aniso` | Set `d=regressions/minimizer/cell-relax`. With pipefail and one OpenMP thread run `python -B "$d/replay_python.py" \| grep -v '^\[' \| python -B "$d/check.py" --python`. For CUDA Python use [round 33](#round-33-replays). The C++ client uses `CELL_CUDA` and omits `--python` on the checker. | CPU Python and CUDA C++ against OpenMM in `verify.jsonl` and `verify-commands`. Check masked endpoints even for the large step budget. |
| cis-grad · `excited-states.rhf.cis-grad` | Run `regressions/scf/tddft/cis-grad/check.py`. Use zero-based singlet indices with `TDA.forces(frame, state=s, h=0.0, analytic=True)`. Compare total forces to negative gradients. | CPU Python, water and formaldehyde against PySCF in `verify-b52e47785.jsonl`. CUDA energy evidence cannot verify forces. |
| hremd-exchange-energy · `sampling.hremd` | Run `regressions/path/replica-exchange/check_hremd.py`. After `HRemd.run`, check receiving energies, tags and rejection rollback. | CPU Python, analytic harmonic exchange probability and 615 acceptances in 1,000 trials in `verify-7df1f69c9.jsonl`. |
| pbe0-proof · [molecular KS IDs](#molecular-ks-campaign) | Select PBE0 in the RKS and UKS adapters in `benchmarks/scf/dft.py`. Check cold and warm energies and forces with the attested extension. | CPU Python, 14 energies and 57 force components against PySCF in `v9707-attested.jsonl` and `v9707-results.jsonl`. |
| hf-rohf-proof · `hf.rohf.energy`, `hf.rohf.gradient` | Follow `merge-d57e9c4cc/commands.jsonl` for the four `benchmarks/scf/bench_rohf.py` rows. Check Frame writeback for energy and forces. | CPU Python, PySCF in `merge-d57e9c4cc/attested.jsonl` and `merge-d57e9c4cc/public.jsonl`. The 50-atom timing used STO-3G. The larger basis did not converge on that input. |

## Round 16 replays

Use the [backend lookup](#backend-lookup) for CPU and CUDA state. For rows
without a catalogue ID, follow the named chapter row at the product revision.
Run from the product root with the [staged package](#cpu-python-replays).
Append the product root to PYTHONPATH for repository imports. Set `T` to the
job's scratch directory and `pkg` to its private copy of `python/`.
Evidence paths below start at the [slug directory](#landed-on-dev), outside
`final/`. Each Python replay here exercised CPU. Native CUDA evidence has
a separate entry where available.

| Slug and catalogue ID or chapter row | Public entry point and replay | Reference and backend evidence |
| --- | --- | --- |
| nvt-rollback-proof · `mc-nvt` | Run `python -B regressions/mc/metropolis/nvt_transaction/nvt_python.py`. Check the rejected rebuild after the boundary crossing and compare split and continuous `MC.run` calls. The bulk client is `replay.py` in the same directory. | LAMMPS 20250722, CPU rollback and counters in `verify-83fc9d944.jsonl`. The catalogue's CUDA scope concerns native sampling. |
| xtb-bomd · `xtb-bomd` | Run `python -B regressions/semiempirical/ipea-xtb/bomd.py` with separate stdout and stderr. Use `IPEA` with forces enabled and `VelocityVerlet`. Only pin generation takes `--pin --parameters FILE`. | CPU, 50 xtb 6.8.0 trajectory records in `recheck.jsonl`. SCC residual criteria differ, so the raw times do not establish a speed comparison. |
| lowdin-ground-python · [Löwdin charge and spin](../../../../docs/roadmap/multiscale.md) | Run `python -B -m pytest -q "$pkg/tests/test_scf.py::TestLowdin"` with HF enabled. Call `lowdin_charge(frame)` and `lowdin_spin(frame)` after RHF or UHF convergence. | CPU PySCF comparisons and ECP checks in `verify5879.jsonl`. See [standalone CUDA HF](../../../../docs/roadmap/observables.md) for the separate native path. |
| pw-d2-python · [pw-periodic-d2](../../../../docs/roadmap/dft.md) | Run `python -B regressions/pw/d2-dispersion/python.py "$T/d2.jsonl"` with PW enabled. The required argument is an output file. Use `PW(dispersion=model)` with `D2`. Self images change energy and stress only. | CPU, nine QE 7.6 decks and seven correction comparisons in `head.jsonl` using `verifyhead.txt`. See the chapter's PW D2 row for native CUDA. |
| sw-python · `forcefield.sw` | Run `python -B regressions/forcefield/sw/sw.py`. Use `StillingerWeber(name, threebody=...)` with metal-unit Evaluate. Repeat on reordered rows and compare by tag. | CPU Python, 22 LAMMPS 20250722 pins in `verify-58c3a984b.jsonl`. The same record covers native CUDA checks in three precisions. Full SW timing does not qualify pair-only SW. |

## Round 18 replays

Read each ID with the [backend lookup](#backend-lookup) on the product branch.
For RB use the named chapter row. Evidence paths start in the
[slug directory](#landed-on-dev), outside `final/`. Run Python clients from
the product root with the [staged package](#cpu-python-replays).
The entries below describe the runs at the cited revisions.

| Slug and catalogue ID | Entry point and replay | Evidence by backend |
| --- | --- | --- |
| dftb0-proof · `dftb0-energy`, `dftb0-charges`, `dftb0-forces` | Run the Python block in `regressions/semiempirical/dftb0/REFERENCE.md` with DFTB+ 26.1 on PATH. The adapter reads all three observables from one `atomiverse.DFTB0().forces(frame)` calculation. | `verify-48fd57662.jsonl` covers five systems on CPU Python and CUDA C++. CUDA missed the speed target. No CUDA Python binding was exercised. |
| hf-damping · `hf.damping` | Set `RHF.damping` to 0 or 0.4 before `run(frame)`. Run `pytest tests/test_hf_bindings.py -k damping` from the staged Python directory. When loading that file with runpy, add the staged tests directory to PYTHONPATH for helper imports. Compare only converged energies across programs. | CPU `91a649f36`, PySCF 2.15.1, `verification.jsonl`. Use the corrected vdrive replay. The early density response is a separate Atomiverse check. |
| pile · `md.pimd` | Call `atomiverse.path.Pimd.set_local_pile(tau_centroid)` before running the polymer. Run `regressions/path/pimd/check_pile.py` and its sibling `check_harmonic.py`. Keep the polymer across continuation calls. | CPU `e11299d77ed35bcfc403f6eb33d27b20f0aaeba8.jsonl` covers equal-mass free and harmonically trapped modes against closed forms. |
| lj-expand · `forcefield.lj-expand` | Use `PairLJExpand(eps, sigma, delta, cutoff, shift)` in Evaluate or MD. Give the neighbor list the physical cutoff `cutoff + delta`. Run `regressions/forcefield/lj-expand/replay.py` for zero-step MD. The `--zero-delta` control must fail. | CPU `13abf36`, `verified.jsonl`, 38 LAMMPS 20250722 records. |
| pw-bands-dos-cuda · `dft.pw.bands-dos` | Link `regressions/pw/bands-dos/spectrum.cpp` against the PW build and run `spectrum spin-fd 1e-8` from the product root. Set `ATV_BENCH_BANDS_DOS` to the absolute executable path for the live benchmark. The archived sections have no CTest target or regression runner. | CPU C++ `046084ab8`, `ind046.jsonl`, five QE 7.6 comparisons via `Bands.compute` and `Dos.compute`. The slug does not establish CUDA coverage. |
| rb-proof · [Multi/harmonic torsion (RB)](../../../../docs/roadmap/force-fields.md) | Run `regressions/forcefield/rb-proof/evaluate.py cpu` and repeat with `cuda` in the GPU job. Store raw IDs in the Frame and mount `dihedral.MultiHarmonic(rows)`. Pad the coefficient table with a leading zero row for one-based IDs. | CPU and CUDA Python Evaluate and zero-step MD, `verify-d8e73cb1c.jsonl`, LAMMPS 20250722. For CUDA MD request pressure as in [dimer.py](../dimer.py) before `run(frame, 0)` or the six virials can read as zero. |

## Round 19 replays

Use the [backend lookup](#backend-lookup) for each ID on the product branch.
UMP2 uses the chapter row. Evidence paths below start in each [slug
directory](#landed-on-dev), outside `final/`. Run the Python files from the
product root with the [staged package](#cpu-python-replays). Use HF for the
SCF clients. Run CUDA cases in the GPU job. CPU-only evidence describes the
specific entry point exercised.

| Slug and catalogue ID | Entry point and replay | Evidence by backend |
| --- | --- | --- |
| viscous · `md.viscous` | Attach `atomiverse.md.FixViscous(gamma, scales)` with `MD.set_evaluator`. Run `benchmarks/compare/viscous/replay.py` for initial drag and continuation. The `--wrong-scale` control must fail. | CPU Python, 15 LAMMPS 20250722 checkpoints in `verify-f001c366.jsonl`. |
| harmonic-angle-proof · `forcefield.angle-harmonic` | Run `regressions/forcefield/harmonic-angle-proof/proof.py --cuda` for both devices. Index the Harmonic tables by raw angle ID, convert equilibrium angles to radians and request pressure before zero-step CUDA MD. | CPU and CUDA Python Evaluate and MD, 84 paired LAMMPS 20250722 records in `repair-cbc0aed25.jsonl`, rechecked in `verify-cbc0aed25.jsonl`. |
| cuda-damped-coulomb-python · `forcefield.coulomb.dsf`, `forcefield.coulomb.wolf` | Run `regressions/forcefield/damped-coulomb/replay.py --device "$device" --driver "$driver"` for each combination of `cpu`, `cuda` and `evaluate`, `md`. Defaults cover CPU Evaluate alone. Each invocation checks both styles. | Python, 68 LAMMPS 20250722 cases per driver and device in `138cpu.jsonl` and `138cuda.jsonl`. |
| rhf-tdhf-python · `excited.tdhf` | After `rhf.run(frame)`, call `atomiverse.scf.TDHF(rhf).run(n, channel)`. Set `d=regressions/scf/tddft/tdhf`. Run `python "$d/tdhf.py" --prefix` separately, then pipe the debug output as shown below. | CPU Python, PySCF 2.15.1 diagnostics in `verify-public.log`. The CUDA catalogue entry does not establish Python coverage. |
| delta-scf-lowdin · `hf.delta_scf.lowdin` | Run `regressions/scf/uhf/delta-scf/compare_lowdin.py`. Request `UHF.delta_scf(frame, i, count, style, lowdin=True)` and read `lowdin_charge` and `lowdin_spin` on the result. The ground-state accessors describe a different determinant. | CPU Python, six PySCF 2.15.1 cases in `review-a64c41f86/publica64.stdout`. |
| speed-cuda-ump2 · [UMP2](../../../../docs/roadmap/post-hf.md) | Build `regressions/scf/mp2/ump2-open-shell.cpp` as a standalone HF client. Run without arguments. A CUDA build with `ATV_HAS_CUDA` also runs `cuda::scf::MP2` on UHF. Python MP2 accepts closed-shell references only. | CPU and CUDA C++, PySCF 2.15.1 energies and spin-density preservation in `446bce1ed.jsonl`. See `446bce1ed-verify.jsonl` for profiling. |
| d3zero-python · `dft.d3zero.forces` | Run `regressions/scf/dispersion/molecular-d3-zero/replay.py`. Use `Evaluate(device="cpu", units="metal").set_evaluator(D3Zero())`. | CPU Python, 20 simple-dftd3 1.7.0 evaluations at `2656cf0bf` in `head-check.jsonl` and `simplify.jsonl`. See [native CPU and CUDA](public-replays.md#molecular-d30) for the separate C++ replay. |
| nddo-uhf · `semiempirical.am1.uhf` | Run `regressions/semiempirical/am1/python_uhf.py --device "$device"` for `cpu` and `cuda`. Reuse standalone `AM1(multiplicity=mult, device=device)` across warm calls. CUDA supports up to 32 AOs here. | CPU and CUDA Python, five OpenMOPAC 23.2.5 pins in `ff4f1b32d/results.jsonl`. The different density criteria prevent a matched-threshold speed claim. |

For TDHF, the checker needs both the transition records and the solver
diagnostics. Keep stderr in the pipeline and propagate failures.

```bash
set -o pipefail
d=regressions/scf/tddft/tdhf
ATV_LOG_LEVEL=debug python -u "$d/tdhf.py" 2>&1 | python "$d/check.py"
```

## Round 20 replays

Use the [backend lookup](#backend-lookup) on the product revision for each
catalogue ID. Chapter links identify features without a dedicated ID.
Evidence paths start in each [slug directory](#landed-on-dev), outside
`final/`. These records describe the interfaces exercised at the cited
revisions. The CASCI and normal-mode decisions in the [historical
controls](public-api-prerequisites.md#read-only-replay) are resolved.

Run Python clients from the product root with the [staged package](#cpu-python-replays).
Use HF for molecular electronic structure and PW for the periodic example.
Run pytest paths relative to the staged Python tree. Run the merge check
from the coordinator after the job, as described in [the skill](../SKILL.md#verifying-the-prerequisite-procedure-itself).

| Slug and catalogue ID | Public call and replay | Evidence by backend |
| --- | --- | --- |
| bond-harmonic-type-bounds · [Harmonic bond / angle](../../../../docs/roadmap/force-fields.md) | Run pytest `tests/test_evaluate_mirrors.py -k harmonic_bond`. Evaluate rejects unequal `bond.Harmonic(K, r0)` lengths at attachment and missing raw type indices at run time. | CPU passed six LAMMPS 20250722 dimers. CUDA passed four separated dimers and failed both coincident cases at this revision. See `verify-89279ae96.jsonl` and the separate `cuda-bond-harmonic-coincident-zero-rest` item. |
| casci-python · `post-hf.casci.energy` | Run `regressions/scf/multireference/casci.py`. Read active energy from `CASCI(rhf).run(frame, ncas=2, nelecas=2).e_cas` and total energy from `e_casci`, both in Hartree. | CPU Python, H₂ and water against PySCF 2.15.1 in `87e9a777.jsonl`. |
| pw-pbe-fixed-empty-mesh · [PW PBE fixed empty-spin mesh](../../../../docs/roadmap/dft.md) | Follow the 4.20 Å triplet H₂ example and comparison in `regressions/pw/empty-spin/REFERENCE.md`. Match the empty minority channel at all eight k points to `pbe-mesh-polarized`. Keep the cold-start failure. The shell crossing under strain excludes stress. | CPU Python energy and forces and C++ occupation witness against QE 7.6 in `f96763409.jsonl`. |
| direct-rpa-python · `excited-states.direct-rpa` | With equal OpenMP thread counts for both programs run `python -m benchmarks.compare.direct_rpa`. After RHF convergence, `scf.DirectRPA(rhf).run().omega_ha` gives all singlet poles. | CPU Python, 640 poles for eight waters against PySCF 2.15.1 in `verify-8db8cd1e9.jsonl`. |
| scs-mp2-python · [SCS-MP2 / SOS-MP2](../../../../docs/roadmap/post-hf.md) | Run pytest `tests/test_hf_bindings.py -k mp2_spin_scaling`. Pass `os_scale` and `ss_scale` to `scf.MP2(rhf, **scales)`. The raw channels stay unscaled. | CPU Python against PySCF 2.15.1 in `results.jsonl`. See `replay.txt` for native CUDA diagnostics. CUDA Python at 428e2fed1 accepts unit scales only. |
| d4-molecular-python · `dft.d4.molecular` | Run `regressions/scf/dispersion/d4-molecular.py`. Compare `D4(charge=charge, s9=s9).forces(frame)` to the negative gradient and check the ATM difference. | CPU Python and native CUDA, six dftd4 4.3.1 records in `verify-f76c156c5.jsonl`. |
| normal-modes-live · `normal-modes` | Run pytest `tests/test_vib.py -k run_from_cartesian`. Call `Hessian().run_from_cartesian(frame, matrix)` with a float64 Cartesian Hessian in eV/Å². The separate `regressions/response/vibrations/check_normal_modes.py` requires the compiled `normal_modes.cpp` client as its argument. | CPU Python and C++ in `verify-964e2aa39.jsonl`. Use the electronic oracle interpreter for byte comparisons of versioned pins. |
| split-src-cpu-scf-internal-integral-derivatives-cpp · `hf.rhf.gradient`, `hf.uhf.gradient`, `hf.rhf.hessian`, `hf.uhf.hessian` | Reuse the RHF and UHF force comparisons in `benchmarks/scf/hf.py` and the Hessian replay commands in `verify/reg.cmd`. The split adds no public call. | CPU PySCF force comparisons and archived Hessian checks in `verify/comparison` and `verify/reg.out`. |
| cuda-const-pot-bo · `electrodes.bo-cholesky` | Run the CPU and CUDA builds of `regressions/md/constant-potential/const-pot-bo-constrained.cpp`. Give `check_const_pot_bo.py` in that directory the CPU output first and CUDA second. Repeat separately with `bo.rebuild_matrix_every_step = true` in the scratch client. | Public C++ MD, 24 constrained records per backend per replay against analytic minima and paired outputs in `verify-4c7db2d29.jsonl`. |
| optb88-molecular-python · `dft.rks.energy`, `dft.uks.energy`, `dft.rks.gradient`, `dft.uks.gradient` | Run pytest `tests/test_scf.py -k optb88_molecular_selector`. Set `xc="OptB88VdW"` on RKS or UKS. Molecular coverage is semilocal with original PW92 and excludes nonlocal correlation and dispersion. | CPU Python, PySCF 2.15.1 and LibXC 7.2.2 in `verify-e28d0727f/comparison.txt` and `verify-e28d0727f/pins.jsonl`. |

## Round 21 replays

Read both backend fields by ID with the [backend lookup](#backend-lookup).
The evidence below covers only the indicated public paths. Paths in the
last column start at the [evidence root](#landed-on-dev) directly under
`atomiverse-capability/`, without `final/`. Run Python clients from the
product root with the staged environment above. Use the copied tests for pytest.

| Catalogue ID | Public path and replay | Evidence |
| --- | --- | --- |
| `forcefield.lj-pme` | CPU Python needs KSPACE and NEIGHBOR for `set_neighbor`. Run `regressions/longrange/lj-pme/lj-pme-proof.py` for `PairLJPME`, `LJMix` and `LJPart`. For Python CUDA use the [paired replay](#round-38-replays). | LAMMPS 20250722, 45 Evaluate and three deforming MD cases in `lj-pme-python-finish/verified.jsonl`. |
| `semiempirical.gfn2` | CPU `single_point(frame, GFN2())` via `regressions/semiempirical/gfn2-xtb/public.py`. Compare all 45 signed force components. The four pins do not resolve the separate 373-atom energy discrepancy. | xtb 6.8.0 in `gfn2-force-vector/recheck-73a58f2e.jsonl`. |
| `dft.b2plyp.energy` | CPU `RKS("STO-3G", "B2PLYP", tol=1e-12).b2plyp(frame)`. Run `python -m pytest tests/test_scf.py::TestRKS -k b2plyp` from the staged Python tree. Use `benchmarks/scf/bench_b2plyp.py` for the double-hybrid row. Read the corrected total from `result.e_tot`. | PySCF 2.15.1 in `b2plyp-python/verify-c3b23fb4.jsonl`. |
| `hf.rhf.multipoles` | CPU `Evaluate(units="metal").set_evaluator(rhf, multipoles=True).run(frame)` via `regressions/scf/properties/rhf_multipoles.py`. Keep the charged-system origin shifts. | PySCF 2.15.1 in `multipole-python/fresh.jsonl` and `multipole-python/verify4.stdout`. |
| `excited-states.rt-tdhf` | Pair `RTTDHF` with `RHF` and `CudaRTTDHF` with `CudaRHF`. Run `python -m pytest tests/test_rt_td.py` from the staged Python tree for frozen and interacting trajectories. Use `regressions/scf/rt-td/trajectory.cpp` for the PySCF comparison. | CPU and CUDA against PySCF 2.15.1 in `rt-td/verify-41c183ee.jsonl`. |
| `multiscale.gb-obc1`, `multiscale.gb-obc2` | In `regressions/multiscale/gb_obc2`, run `python compare.py ./evaluate_python.py --model obc1 --device cuda` with the staged interpreter first on PATH. This also runs CPU. Repeat with `GB_PERMUTE=1` and run `python repeated_evaluate.py --model obc1 --device cuda`. Substitute `obc2` for OBC-II. The client routes diagnostics to stderr. | OpenMM 8.6.1.dev-b399af4 and FP64 CPU parity in `cuda-gb-obc1/verify-8b0f12ab3.jsonl`. |
| `md.langevin` | Add `-DCMAKE_PROJECT_Atomiverse_INCLUDE="$PWD/benchmarks/compare/langevin/clients.cmake"` at configure time. Build `ramp_cpu` and `ramp_cuda` in their respective builds. Run `python benchmarks/compare/langevin/ramp.py "$B/ramp_cpu"` with B set to the CPU build. In the GPU job use the CUDA build and `"$B/ramp_cuda" --device cuda`. | LAMMPS 20250722, 96 targets including continuation and outer rRESPA on both devices in `langevin-verlet-ramp-clock/independent-29a8f94a0.jsonl`. |
| `dftb3-dampxh` | CPU `regressions/semiempirical/dftb3/dampxh.py` calls `forces(frame)` on `DFTB3(DftbSkSet.threeob)` with `hubbard_du_ha = k3obHubbardDerivsHa`. Check energy, gross charges and signed forces for all five decks. | DFTB+ 26.1 in `dampxh-finish/verify-cc073ba5.jsonl` and `dampxh-finish/verify-0da68a9a.jsonl`. |

## Round 22 replays

Use the [backend lookup](#backend-lookup) for both CPU and CUDA at the product
revision. The evidence column identifies the paths exercised here. Read files
relative to the [evidence root](#landed-on-dev) without `final/`. Run clients
from the product root. Include that root on PYTHONPATH for scripts importing
`benchmarks`. Use PySCF 2.15.1 for the molecular comparisons.

| Catalogue ID | Public path and replay | Evidence |
| --- | --- | --- |
| `post-hf.nevpt2.energy` | Run `regressions/scf/multireference/nevpt2.py`. Read `NEVPT2(rhf).run(frame, ncas, nelecas).e_nevpt2`. Frame keeps the reference energy. | CPU, two pins including zero PT2 for full-space H₂. See `nevpt2-python/verify-0d26860b0.jsonl`. |
| `post-hf.rmp2.energy` | Select `rmp2.631gs.frozen.energy` in `benchmarks/scf/bench_rmp2.py` for `MP2` and `CudaMP2` with `frozen=11` on eleven waters. Compare both spin contributions and the all-electron control separately. | CPU and CUDA accuracy passed. CUDA missed the speed gate. See `frozen-core-mp2-proof/verify-47fe89cd5.jsonl`. |
| `dft.rks.energy` | Use `row("RKS", "PBE0", "energy", ["water_chain16"], basis="def2-SVP")` in `benchmarks/scf/dft.py`. Check convergence before comparing energies. | CPU, 14 iterations on 48 atoms. See `pbe0-chain16-convergence/verify-1c5a8bd.jsonl`. |
| `dft.roks.energy`, `dft.roks.gradient` | Follow `docs/tutorial/methods/scf-roks.md`. After a failed `run(frame)` or `forces(frame)`, `spin_contamination()` must raise RuntimeError even after a previous success. | CPU, O₂ and the solvated benchmark. See `roks-python-finish/headcheck.stdout` and `roks-python-finish/headtime.stdout`. |
| `excited-states.ea-adc2` | Run `regressions/scf/adc/ea_adc2.py` for `ADC(rhf).ea_adc2(n)` after RHF convergence. Check signed `energy_ev` and `spec_factor`. Expect separate failures with `--control sign` and `--control strength`. | CPU, 19 roots across five cases. See `ea-adc-python/verify-3fb24fbd.jsonl`. |
| `dft.rks.hessian`, `dft.uks.hessian` | Run `python -B -m benchmarks.compare.ks_hessian` without a system filter for all four cases. Check `RKS.hessian(frame)` and `UKS.hessian(frame)` against displaced PySCF gradients and check exact symmetry. | CPU, water, triplet O₂, ethane and ethyl. See `ks-hessian-python-finish/results.jsonl` and `ks-hessian-python-finish/verify.command`. |
| `optimization.steepest-descent` | Run `regressions/minimizer/sd/replay.py`. Use local CPU Minimize with `SteepestDescent(alpha, device="cpu", max_step=cap)` and scalar int32 `atoms.fixed` on one rank. See [paired cap and anchor checks](#round-38-replays). | CPU Python, 13 OpenMM states and two anchor minima. See `cpu-sd/verify-0ade83aff-independent.jsonl`. |
| `optimization.fr-cg-python` | For the [CPU CG replay](#landed-on-dev), append `--device cuda` to `regressions/minimizer/fr-cg/replay.py` to exercise both local drivers. Check the stationary case stops at iteration two with a budget of 2⁴⁰. | CPU and CUDA, ten OpenMM states. See `cuda-fr-cg-python/verify-ad8986674.jsonl`. |
| `electrodes.dfield-vacuum`, `electrodes.dfield-feedback` | Run `regressions/md/electric-fields/check_dfield.py cuda` for both devices. Register `FixDfield` via `MD.set_evaluator`. Use unwrapped positions for crossings and match displacement-based neighbor rebuilds before timing. | CPU and CUDA, closed-form field pins. See `cuda-dfield/verify-11513a77.jsonl`. |

## Round 23 replays

Read CPU and CUDA state at the product revision via the [backend lookup](#backend-lookup).
These public Python comparisons cover CPU only. Paths below start at the product
root. Evidence paths start at the [evidence root](#landed-on-dev) without `final/`.

### Plane-wave nonlinear core correction

For **pw-nlcc-python**, read the NLCC row in `docs/roadmap/dft.md` alongside
`dft.pw.periodic`. The wider periodic campaign does not establish CUDA Python
coverage for NLCC. With a writable scratch directory in `work`, run
`python -B -m regressions.pw.nlcc.replay "$work/native.jsonl"`. The replay calls
`PW.forces(frame)` then `stress(frame)` and checks all four QE 7.6 records
and both core effects. The standalone pin checker accepts subsets.
Repeat with `--strip-all "$work/stripped.jsonl"` in place of the output argument.
Expect exit 1 and a failed core effect for each spin treatment.
See `pw-nlcc-python/verify-5335541d8.jsonl`.

### Restricted TD-DFTB

For **td-dftb-pin-finish**, look up `td-dftb-pin`. Follow the pipeline in
`regressions/semiempirical/td-dftb/REFERENCE.md` with DFTB+ 26.1 on PATH and
`SK` pointing to mio-1-1. Pipe both decks and both channels to `public.py`.
Check `DFTB2.td_casida(frame, 2, channel)` at fixed Cartesian coordinates
in 20, 4 and 6 Å boxes. Keep the dark first root when comparing oscillator
strengths. See `td-dftb-pin-finish/verify-0acac277.jsonl`.

### Molecular GGA family

For **gga-family-proof**, use the four [molecular KS campaign](#molecular-ks-campaign)
IDs. Run `python -B -m tools.pyscf_oracle.pin_gga_family` with PySCF 2.15.1.
Match the def2-SVP PBEsol, RevPBE and RPBE cases by row and system to the
CPU adapter in `benchmarks/scf/dft.py`. The 21 cases yield 21 energies and
12 moving-grid force arrays. See `gga-family-proof/head-52cf04579/verify-accuracy.jsonl`.
For the two evidence links, check `doxygen --version` in the manual build
environment first. The successful strict build used Doxygen 1.9.8.

### Restricted MP2 Hessian

For **mp2-hessian**, look up `post-hf.rmp2.hessian`. Run
`python -B -m tools.pyscf_oracle.pin_mp2_hessian` with PySCF 2.15.1.
Use `benchmarks/scf/bench_mp2_hessian.py` and the adapters in
`benchmarks/scf/hf.py` for the all-electron Cartesian comparison.
`scf.MP2Hessian(mp2).run(frame)` returns an atom-major matrix in eV/Å².
The adapter converts it to Ha/Bohr² before comparison. Check the input
coordinates remain unchanged. See `mp2-hessian/records-2222.jsonl` for
the four water pins and the 24-atom chain.

## Round 24 replays

Read each ID through the [backend lookup](#backend-lookup) on the product
branch. The five captures below cover CPU Python. For CUDA and CPU Python
FCI see [full CI](README.md#closed-shell-full-ci-fci-python). Evidence paths
here start at `atomiverse-capability/` and include the actual directory name.

- **qmmm-mechanical-finish** · `multiscale.qmmm-mechanical`.
  Run `regressions/multiscale/qmmm/compare_mechanical.py` and
  `compare_lattice.py` beside it with OpenMM available. Set the unsigned
  `qm` column, attach RHF with `coupling.set_engine(rhf)` on
  `QmmmMechanical(coeffs, cutoff)` and call
  `Evaluate(units="metal").set_evaluator(coupling).run(frame)`.
  Check the vacuum QM energy and subtract vacuum forces for the OpenMM
  cross term. See `qmmm-mechanical/recheck-b522de380.jsonl` for the PySCF
  and OpenMM checks, including link projection.
- **settle-python-finish** · `md.settle-python`.
  See the [current water registration and replay](#round-31-replays).
- **cc2-python** · `post-hf.cc2.energy`.
  Run pytest on the staged `tests/test_hf_bindings.py -k cc2`.
  Exercise `scf.CC2(rhf, diis=enabled, tol=1e-12).run(frame)` with both
  settings. Compare RHF, correlation and total energies in Ha against
  PySCF RCCSD with CC2 enabled. Frame energy is the correlated total in eV.
  See `cc2-python/vf686-pins.jsonl` and `cc2-python/vf686-state.jsonl`.
- **ipea-hessian-python** · `semiempirical.ipea`.
  Run `regressions/semiempirical/ipea-xtb/hessian.py`. Attach `IPEA()` with
  `Hessian.set_evaluator` and read `result.hessian` and `result.frequencies`
  after `run(equilibrium)`. Check all 225 methane entries in eV/Å² and nine
  projected modes in cm⁻¹ against xtb 6.8.0. See
  `ipea-hessian-python/verify-head.jsonl`.
- **hf-diis** · `hf.diis`. Link `regressions/scf/rhf/rhf_diis.cpp`
  against the HF build. With pipefail enabled run
  `./rhf_diis | python -B regressions/scf/rhf/check_diis.py`.
  The checker needs native records on stdin and sets `rhf.diis_space` and
  `rhf.diis_start_cycle` independently before Python runs. Use spherical
  def2-SVP on both sides. CUDA exposes read-only controls. See
  `hf-diis/recheck06/grid.jsonl` for PySCF trajectories and occupied spaces.

## Round 25 replays

Use the [backend lookup](#backend-lookup) with each ID for current product
state. The captures below identify the Python paths verified on the merged feature branches.
Evidence paths start at `atomiverse-capability/`. Run scripts from the product
root and pytest from the copied `python/` directory.

### CPU and CUDA

- **bar** · `sampling.bar.work`. Use `atomiverse.sampling.bidirectional_work`
  with two real-unit Evaluate endpoints and two fixed-topology sample streams.
  Consume the iterator as in `benchmarks/sampling/bench_bar_work.py`. Check
  signed reduced work in both directions, including unequal sample counts
  and a skew cell. The observable is endpoint work. Estimate free energy
  separately. See `bar/eff22e12d/independent/verify.jsonl` for 386 OpenMM
  records and FP64 parity.
- **hf-polar** · `hf.polarizability`. Run `python -B -m pytest tests/test_rhf_polarizability.py`
  with HF enabled. Call `polarizability(frame)` on RHF and CudaRHF. Use
  `benchmarks/scf/bench_polarizability.py` for the six PySCF finite-field
  comparisons. Keep the tight convergence setting for the water chains.
  See `hf-polar/verify-d2dabd6bd.jsonl`. This replay does not establish
  formal roadmap qualification.

### CPU Python only

- **mie-cut** · `forcefield.mie-cut`. Run
  `python -B benchmarks/compare/mie-cut/replay.py` for all 14 LAMMPS
  20250722 cases through both `Evaluate.run(frame)` and `MD.run(frame, 0)`.
  Import `MieCut` from `atomiverse.potentials.pair`. See
  `mie-cut/independent-4dd642c7c.jsonl` and the positive-depth overlap
  check in `mie-cut/recheck-4dd642c7c.jsonl`.
- **mk-python** · `mk`, `chelpg`. Run
  `python -B regressions/scf/properties/h2o_esp.py`. Call
  `scf.MKCharges().fit(rhf, frame)` and `scf.ChelpgCharges().fit(rhf, frame)`
  after convergence, preserving geometry, species and atom order.
  The CUDA entries cover native fits. See `mk-python/verify-429c0bb0.jsonl`
  for the PySCF 2.15.1 water comparison.
- **am1-bomd** · `semiempirical.am1-bomd`. Attach `AM1` with
  `MD.set_evaluator`. Run
  `python -B regressions/semiempirical/am1/python_bomd.py --reference tools/tb_oracle/inputs/mopac/live-23.2.5/am1-bomd.jsonl`.
  Omitting the reference skips the trajectory comparison. Use OpenMOPAC 23.2.5 for
  the native Hamiltonian and keep the SQM overlap comparison separate.
  See `am1-bomd/verify-1304a75e4.jsonl` for both 10 fs trajectories.
- **classical-polarization-python** · `electrodes.classical-polarization-python`.
  Run `python -B regressions/md/classical-polarization/replay.py`.
  Retain the observer passed to local `MD.set_observer`. Read its
  `dipole` and `polarization` after each step on the same Frame so
  image crossings contribute. See [tilted cells](#round-36-replays). See
  `classical-polarization-python/verify-f115cec2.jsonl` for analytic checks.
- **hf-level-shift** · `hf.level_shift`. Run
  `python -B -m pytest tests/test_hf_bindings.py -k rhf_level_shift`. Set
  `RHF.level_shift` in Ha before `run(frame)`. With a core guess,
  iteration two measures the first shifted update. Check converged
  physical energies separately. CUDA exposes a read-only property.
  See `hf-level-shift/8689acd2.jsonl` for PySCF verification.

## Round 26 replays

Use [backend lookup](#backend-lookup) for the IDs below. Evidence paths
start at the capability evidence root, directly under each slug without
`final/`. Run scripts from the product root and pytest from the Python copy.

### CPU Python

- **species-density-python** has no separate catalogue ID. Look up
  `git show dev:docs/roadmap/electrodes.md | grep 'Species density profile'`.
  Run `python -B -m pytest tests/test_species_density_profile.py`. Keep
  the same `md.SpeciesDensityProfile` attached via `MD.set_observer` across
  the volume change. Compare `mean_density` with the mean of the two
  separately normalized profiles. See `species-density-python/recheck-7755688d5.jsonl`.
- **capacitance-fluctuation-python** · `electrodes.capacitance-fluctuation`.
  With Bash pipefail enabled, set `d=regressions/md/electrode-observables`
  and run `python -B "$d/pin_capacitance_charge_fluctuation.py" | python -B "$d/check_capacitance_charge_fluctuation.py"`.
  The checker reads 15 Limmer samples from stdin and registers
  `md.CapacitanceChargeFluctuation` on local MD.
  See `capacitance-fluctuation-python/verification.jsonl`.
- **oniom-two-python** · `multiscale.oniom-two`. Run
  `python -B regressions/multiscale/oniom/compare.py`. Attach RHF with
  `QmmmOniom.set_engine` and the resulting term with `Evaluate.set_evaluator`.
  Check mixed and all-QM masks against the PySCF and OpenMM terms.
  See `oniom-two-python/recheck-51b8d9e4.jsonl`. The separate warm RHF
  discrepancy on the larger system is outside this four-case replay.
- **casscf-python-finish** · `post-hf.casscf.energy`. Run
  `python -B -m pytest tests/test_hf_bindings.py -k casscf`.
  Compare `scf.CASSCF(rhf, 2, 2).run(frame).e_casscf` with PySCF in Ha.
  The electronic Frame energy is in eV. See `casscf-python-finish/v12-api.out`
  and `casscf-python-finish/v12-perf.jsonl`.
- **shell-spin** · `shell-spin`. Run
  `python -B benchmarks/compare/dftb2-shell-spin-dftbplus/run.py` without
  `--side` for the DFTB+ 26.1 O₂ and NO pins and the collapsed-spin control.
  Set `DFTB2.spin_w_ha` to `av.kDftbSpinConstantsPbeHa` on the mio method.
  The row-reordering solve lives in `regressions/semiempirical/dftb2/shell-spin-reorder.cpp`.
  See `shell-spin/verified-cf0164e55.jsonl`.

### CPU and CUDA evidence

- **speed-uhf-tda** · `excited-states.uhf-tda`. After UHF convergence
  call `av.UHFTDA(mf).run(n_states)` on CPU. Run the standalone
  `regressions/scf/tddft/uhf-tda.cpp` client with `o2` and `water` for
  paired native spectra. Its `h32` replay is CPU only. See
  `speed-uhf-tda/verified-f92d52e06.jsonl`. Different SCF stopping
  conditions make the scaled CUDA timing indicative only.
- **cuda-hessian-general-forces** · `fd-hessian`. Use
  `Hessian(device=device).run(frame)` after attaching evaluators.
  Run `python -B -m pytest tests/test_vib.py -k hessian` with CUDA enabled.
  For the 19 paired replays run
  `python -B regressions/response/vibrations/check_fd_hessian.py "$fd_cpu" "$fd_gpu"`
  with the standalone CPU executable first and the CUDA executable second.
  See `cuda-hessian-general-forces/verify-2b1b21afb.jsonl`.
- **debt-small-cleanup** adds no public method or catalogue row.
  Use `hf.rhf.energy` for the water RHF check. See
  `debt-small-cleanup/verify-803344138.jsonl` for CPU and CUDA checks
  and LAMMPS comparisons. CUDA lacks a separate gradient threshold,
  so the 48-atom timing cannot establish matched convergence.

## Round 28 replays

Read each ID through the [backend lookup](#backend-lookup) on the product
revision. Paths below start at the [evidence root](#landed-on-dev) without
`final/`. Run paired clients with the CUDA extension in the GPU job.

- **`sampling.umbrella.python`** — Follow [umbrella windows](README.md#umbrella-windows)
  for the CPU Python replay. See `umbrella-python-finish/jobs.jsonl` and
  `umbrella-python/opt3-finish-cf63b014a.jsonl`. The native CUDA check
  covers C++ registration only.
- **`mk` and `chelpg`** — Use the [round 25](#round-25-replays) CPU Python
  client. For paired native fits build `regressions/scf/properties/h2o_esp.cpp`
  with CUDA enabled. Run the binary from `regressions/scf/properties` beside
  its data files. Check both molecular and supplied potentials. Refit
  the archived samples to separate PySCF regeneration noise from fit errors.
  See `speed-esp-fit/verify-a9a4dd868.jsonl` for PySCF 2.15.1 and FP64 parity.
- **`sampling.fep.public`** — Run
  `python -B regressions/sampling/free-energy/fep_public.py --device cuda`.
  This also drives CPU. Check both endpoint derivatives and the final Frame
  at B for LJSoft and CoulSoft. See `cuda-fep-public/7ef319e.jsonl` for
  12 OpenMM Reference windows.
- **[Potential profile](../../../../docs/roadmap/electrodes.md)** — Read the
  Ψ(z) row on dev as this observer has no dedicated catalogue ID. Run
  `python -B -m pytest -q tests/test_potential_profile.py` from the copied
  Python tree. Confirm both device parameters ran. Without `_CudaMD` the
  fixture selects CPU alone. Attach `md.PotentialProfile` to local MD with
  `set_observer`. See `cuda-potential-profile-python/verify-b7fd.jsonl`
  for the signed two-sheet solution, snapshot ownership and box edits.
- **`hf.mulliken`** — Run
  `python -B regressions/scf/properties/mulliken-ground/check.py` on CPU.
  After RHF or UHF convergence, unpack `charges, spins = method.mulliken()`.
  Check both sums and each atom. See `mulliken-ground-python/verify-bc577af94.jsonl`
  for six PySCF 2.15.1 Cartesian and spherical comparisons.
- **`optimization.fire-python`** — Run
  `python -B regressions/minimizer/fire-quadratic/replay.py --cuda` for
  both devices. Check clipping, mixing, reset and the first stopping move.
  See `cuda-fire-trajectory-proof/verified-c301.jsonl` for 12 analytic
  checkpoints and OpenMM force and energy pins.
- **`dft.pw.ts`** — Follow the Python commands in
  `regressions/pw/ts-dispersion/REFERENCE.md` under “Public replay and limits”.
  Pass `PW` and `CudaPW` as positional method names to `replay.py` with
  all ten input decks. Run from the product root for the Si pseudopotential.
  Filter case records before passing both files to the QE checker. See
  `pw-ts-dispersion/verify-a7af94b8b.jsonl` for QE 7.6 energies, forces,
  stress and site volumes.

## Round 27 replays

Read each ID through the [backend lookup](#backend-lookup) on the product
revision. Evidence paths below start at the [evidence root](#landed-on-dev)
without `final/`. Run the paired commands in a GPU job with the CUDA extension.

- **`dft.gpw.spectra`** — For CPU run
  `python -B -m benchmarks.periodic.gpw_spectra python --group matched`.
  The second `python` selects the public client. Replace it with the native
  client path for C++. Build the method with `GpwDft.build(frame)` before
  calling `compute(method, frame)` on `gpw.Bands` or `gpw.Dos`. See [round 31](#round-31-replays)
  for the sodium group. The four misses in `gpw-bands/v56-confirm.jsonl`
  describe the earlier implementation.
- **Weighted Si, same ID** — Run
  `python -B -m benchmarks.periodic.gpw_spectra python si-weighted si-moderate si-changed`
  with `Dos.use_method_k_list = True`. Both CPU clients check 16 electrons
  from weighted occupations and compare the finite window with the analytic
  Gaussian integral. Retain the old window failure of 14.322650 against
  [14.5, 17.5] alongside CP2K's 14.315915. See
  `gpw-si-weighted-integral/verify.spectra.jsonl`.
- **`md.wall-reflect`** — Run `python -B regressions/md/wall-reflect/replay.py`.
  Register `FixWallReflect` via `MD.set_observer`. Keep the reflecting axis
  nonperiodic even in periodic slabs. Compare positions and velocities by
  tag. See `wall-reflect-finish/recheck-19100e8af.jsonl` for CPU coverage
  against LAMMPS 20250722, including the omitted-wall control.
- **`multiscale.qmmm-electrostatic`** — Run
  `python -B regressions/multiscale/qmmm_electrostatic/compare.py` on CPU.
  Supply `atoms.qm` and `atoms.charge`, attach the engine with
  `QmmmElectrostatic.set_engine` and call
  `Evaluate(units="metal").set_evaluator(term).run(frame)`. See
  `qmmm-electrostatic-python/verify-59d4d9f4.jsonl` for OpenMM nuclear
  coupling and PySCF embedded water gradients.
- **`sampling.widom.snapshot`** — Run
  `python -B regressions/mc/metropolis/widom_snapshot.py --cuda` to exercise
  `Widom.sample(frame)` on CPU and CUDA. Check analytic hard-sphere free
  volume and the shifted LJ pins from OpenMM. See
  `cuda-widom-python/verify-1196e1137.jsonl`.
- **`electrodes.charge`** — In `regressions/md/electrode-observables/` run
  `(set -o pipefail && python -B pin_electrode_charge.py | python -B check_electrode_charge.py --device both)`.
  Match `ElectrodeChargeObserver(order, device=device)` to the MD device.
  Supply `atoms.type_id` and `atoms.charge`. Compare all totals and the
  three-slot Frame prefix separately. The catalogue still omits CUDA at
  the time of review. Both devices passed all four closed-form cases in
  `cuda-electrode-charge-python/verify-281dd565c178fc373199eaf4eea6e3071e5871ee.jsonl`.

## Round 29 replays

Use the [backend lookup](#backend-lookup) for each ID at the product revision.
The paths below start at the [evidence root](#landed-on-dev) without `final/`.
They identify the public calls verified at landing.

- **`sampling.metadynamics.1d`** — Run
  `python -B regressions/sampling/metadynamics/replay_1d.py`. Attach
  `Metadynamics1D` with `md.set_evaluator(bias)` and reuse the MD instance
  across `md.run(frame, 1)` calls to preserve hill history. The CPU replay
  checks 22 closed-form samples in `metadynamics-1d/verify-166340e.jsonl`.
- **`dft.pw.periodic`** — With QE 7.6 on PATH and PW enabled, run
  `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python -B -m benchmarks.periodic.pw_python`.
  The client checks explicit grids and compares `PW.run(frame)`, `forces(frame)`
  and `stress(frame)` against QE. Use `--bulk 16` or `--bulk 32` for silicon.
  `pw-periodic-python/verify-d5fb29ed0.jsonl` covers CPU Python. The CUDA
  catalogue entry covers the native method.
- **`md.virtual-sites`** — Run
  `python -B regressions/md/virtual-sites-force-order/replay.py` on CPU.
  Add `--cuda` in the FP64 GPU job to compare both devices. Check parent
  forces and virials after field and wall loads, including combined loads
  across continuation. See the LAMMPS 20250722 comparisons in
  `cuda-virtual-sites-force-order/verified-10d0efc08.jsonl`.
- **`excited-states.rhf.tda-nac`** — Run
  `python -B regressions/scf/tddft/tda-nac/check.py`. Use `TDA(mf)` after
  RHF. Reversing the state indices negates the phase-aligned
  `nac_vectors(frame, i, j)` and preserves `nac_strength(frame, i, j)`.
  See six CPU PySCF 2.15.1 comparisons in `tda-nac/head-aa0ce446.jsonl`.
- **`cell-triclinic`** — Run
  `python -B regressions/forcefield/mic-structural-zero/check.py` in metal
  units. Check exact zero normal force before and after shear through CPU
  `Evaluate` and `Minimize` with `TriclinicCellRelax`. Equal-length images
  need no particular sign. See the harmonic bond row in
  `docs/roadmap/force-fields.md` for the force scope and
  `mic-structural-zero/234312db/check.log` for the CPU OpenMM replay.
- **`excited-states.adc2` and `excited-states.adc2x`** — Run
  `python -B regressions/scf/adc/ee_adc2.py` for CPU `ADC(rhf).adc2(n_states=n)` and
  `adc2x(n_states=n)`. Compare higher roots with the pair-symmetric PySCF singlet
  spectrum. An unprojected search can return a different root order.
  `ee-adc-python/verify-16d904310.jsonl` covers requests for 1 through 32
  states. Campaign migration is separate from this archived CPU replay.

## Round 31 replays

Use the [backend lookup](#backend-lookup) for each catalogue ID on dev.
For features without a dedicated ID, follow the named row in the product
roadmap. Evidence paths below start at the [evidence root](#landed-on-dev)
before the slug. Use the staged Python tree for pytest and the product root
for replay commands. Run CUDA clients in the [GPU job](../SKILL.md#fresh-fp64-comparison).

- **Harmonic bond / angle** in [force fields](../../../../docs/roadmap/force-fields.md).
  Run pytest `tests/test_evaluate_mirrors.py -k harmonic_bond` on CPU and CUDA.
  For current dev, combine the output of `tools/lammps_oracle/pin_bond_harmonic.py`
  and `tools/lammps_oracle/pin_bond_harmonic_mixed.py` in that order.
  Replay all six dimers and both mixed chains through `Evaluate.run(frame)`
  and `MD.run(frame, 0)` in LJ units. At coincidence retain the bond energy
  and check the adjacent bond's force on the shared atom. The four-dimer
  [timing replay](paired-md-timing.md) applies to its pinned revision.
  See `cuda-bond-harmonic-coincident-zero-rest/final-7acc0098.jsonl`.
- **SETTLE** · `md.settle-python`. On CPU, call
  `fix = md.FixSettle(dt, OH, hh)`, then `fix.add_water(tag_O, tag_H1, tag_H2)`
  for every water before `sim.set_observer(fix)`. Run
  `python -u -B regressions/md/constraints/settle_python.py` and capture
  complete JSON lines separately from log messages. Check positions and
  velocities against 16 LAMMPS snapshots and check free translation.
  CUDA coverage uses the native C++ observer. See
  `settle-python-finish/verify-008920.jsonl`.
- **Sodium spectra** · `dft.gpw.spectra`. Run
  `python -B -m benchmarks.periodic.gpw_spectra python --group na-discrepancies`
  and repeat with the native CPU client in place of the second `python`.
  The group name identifies inputs. Require empty `matched_failures` even
  for former misses. Compare analytic local GTH at 150 and 600 Ry with
  CP2K 2026.2 at EPS_DEFAULT 1e-7. Only the separate 150 Ry grid-sampled
  calculation checks the historical energy. See
  `gpw-na-coarse-spectrum/merge-f753ba37-{python,native}.jsonl`.
  These standalone checks cover CPU only.
- **Natural populations** · `multiscale.npa`. Stay at the product root so the
  clients can read `tools/pyscf_oracle/inputs/npa.json`. Follow
  `regressions/scf/properties/npa/REFERENCE.md` to regenerate PySCF pins.
  Set `D=regressions/scf/properties/npa` and capture `python "$D/client.py" cpu`
  and `python "$D/client.py" cuda` separately. Run
  `python "$D/check.py" pins.jsonl cpu.jsonl cuda.jsonl` with the paths
  to those files in scratch storage. After
  `hf.npa(frame)`, read `npa_population`, `npa_charge` and `npa_spin` from
  `frame["atoms"]`. See `npa/verify-82e19048a.jsonl` for seven PySCF 2.15.1
  cases and `npa/merge-f26b613d2.jsonl` for integration evidence.
- **LibXC 7.2.2 analytic spin PBE endpoints** in [DFT](../../../../docs/roadmap/dft.md).
  Run pytest `tests/test_xc.py` with CPU `xc.evaluate_xc` and CUDA
  `xc.xc_pbe_spin_grid`. Select `endpoint=xc.PbeEndpoint.Libxc722Analytic`
  explicitly. Follow `regressions/scf/xc_spin_domain/REFERENCE.md` to feed
  `points.tsv` to `spin_probe` and `spin_cuda` and compare their output
  with `compare.py`. Check both threshold modes and projected fields.
  The default Native diagnostic differs at 44 of 56 points.
  See `xc-spin-domain-derivatives/verify-3a693de38.jsonl`.
- **RHF Hessian** · `hf.rhf.hessian`. Run pytest `tests/test_rhf_hessian.py`
  for CPU `scf.RHFHessian(rhf).run(frame)`. Check the full Cartesian
  matrix in Ha/Bohr², symmetry, translations and RI rejection. Use
  `python -B -m benchmarks.compare.rhf_hessian --system water_chain8`
  for the live PySCF comparison. See `rhf-hessian-python/verify-head.jsonl`.
  This replay has no CUDA participant.
- **Explicit PW FFT grid** in [DFT](../../../../docs/roadmap/dft.md).
  Run `PYTHONPATH=".:$PYTHONPATH" python -B regressions/pw/fft-grid/check.py`
  on CPU. Set `pw.fft_grid = (24, 28, 30)` in lattice-vector order before
  evaluating forces or stress. Replay the same skew Si₂ QE input with
  `ATV::cuda::pw::PW` in C++. Python `CudaPW` rejects restricted fixed
  occupations. Changing smearing would change the comparison. See
  `pw-fft-grid-proof/verify-8d5fae530.jsonl` for accuracy and the outstanding
  CUDA slowdown.

## Round 32 HF replays

Use the [backend lookup](#backend-lookup) on dev for each ID. Evidence
paths start at the [evidence root](#landed-on-dev) before the slug.
The [round 31 replays](#round-31-replays) also cover this round’s harmonic
bonds, SETTLE, sodium spectra, NPA, spin PBE, RHF Hessian and PW grid checks.

- **Initial guesses** · `hf.guess`. Follow `regressions/scf/uhf/REFERENCE.md`
  for the two PySCF 2.15.1 pin commands in order. Run them with one BLAS
  thread before exporting the staged Atomiverse `PYTHONPATH`. Mixing the
  environments changed the pin output. Redirect to scratch and compare
  with `minao-second-row-pyscf-2.15.1.jsonl` beside the replay.
  From the product root with the HF extension staged, run
  `python -B regressions/scf/uhf/minao_second_row.py`. CPU UHF needs
  `method.init_guess = "minao"`. Inspect both spin densities and the
  metric with `method.initial_density(frame, with_overlap=True)` before
  the first iteration. The 12 Cartesian cases through Cl and the forced
  Hcore control are CPU checks. CUDA evidence covers the separate STO-3G
  replay in `regressions/scf/uhf/minao.cpp`. See `hf-guess/v8bd.jsonl`
  and `hf-guess/v8bd-paired.commands`.
- **RHF through g shells** · CPU `hf.native_rys`, CUDA `hf.device_eri`.
  Regenerate the PySCF records with
  `python tools/pyscf_oracle/pin_rhf_high_l.py tools/pyscf_oracle/inputs/rhf_high_l.json`
  from the product root. Follow `regressions/scf/rhf/REFERENCE.md` for
  the public energy and gradient records. Build `regressions/scf/rhf/rhf_high_l.cpp`
  with HF enabled as C++ for CPU and as CUDA for the device replay.
  The source selects the backend with `__CUDACC__`. Run each executable
  without arguments. Check both `RHF::run` overloads and `RHF::forces`.
  Negate forces when converting to PySCF gradients in Ha/Bohr.
  See `speed-higher-l-integrals/independent-70d677c84.jsonl` for the
  14 public cases and `speed-higher-l-integrals/verify-37d979ddc.jsonl`
  for the subsequent replay.

## Round 33 replays

Read both backend states via the [backend lookup](#backend-lookup) for
each ID on dev. The scopes below describe the public calls verified here.
Evidence paths start at the [evidence root](#landed-on-dev) before the slug.
Use the staged Python environment above, with the product root also on
`PYTHONPATH` for imports from `benchmarks`. Wait for linking to finish
before copying the extension into a private staging directory.

- **GPW mesh** · `dft.gpw.periodic`. Run
  `python -B regressions/gpw/pbe-family/python_k_mesh.py` on CPU.
  Pass `k_mesh`, `k_gamma_centered` and `k_time_reversal` to
  `atomiverse.gpw.GpwDft` before `build(frame)` and `run(frame)`.
  Both Si₄ centerings use full CP2K 2026.2 grids as references with
  folding on and off. See `gpw-k-mesh-python/verified-6c68ea1f.jsonl`.
- **GPW diagonal stress** · `dft.gpw.periodic`. Run
  `python -B regressions/gpw/pbe-family/python_rks.py` on CPU for
  fixed-occupation Γ RKS. Both GPW scripts accept `--pin` for fresh
  CP2K records. Use `ENERGY_FORCE` for numerical stress on water.
  `GpwDft.stress(frame)` returns intensive stress in eV/Å³ with zero
  shear. The Frame stores that vector times volume. See
  `gpw-diagonal-stress-python/ba60d37bc.jsonl`. Neither GPW replay
  establishes CUDA Python coverage.
- **DFTB2 shear** · `dftb2-gamma-shear`. Run
  `python -B regressions/semiempirical/dftb2/dftb2_gamma_shear.py`
  on CPU alongside the multi-k check `dftb2_k.py` in that directory.
  Compare `DFTB2.stress(frame)` and `last_stress()` against the 24-atom
  DFTB+ 26.1 pin. The three simple shears need no factor of two.
  See `dftb2-gamma-shear/verify-df95a7ca6.jsonl`.
- **Langevin clock** · `md.langevin`. Follow the [round 21](#round-21-replays)
  `ramp.py` commands with the matching diagnostic binary and Python
  device. Check setup, continuation, final steps and outer rRESPA among
  all 96 LAMMPS 20250722 targets on CPU and CUDA. See
  `langevin-verlet-ramp-clock-cuda/verify-6587be89a.jsonl`.
- **Gaussian electrode charge** · use the [electrode roadmap](../../../../docs/roadmap/electrodes.md)
  row of that name. There is no separate catalogue ID. In
  `tools/metalwalls_oracle/inputs/metalwalls/gaussian-electrode-charge`
  run `python -B pin_gaussian_coul.py cases.json` with mpmath and save stdout.
  From the product root feed it on stdin to
  `python -B regressions/md/constant-potential/gaussian-coul-python.py both`
  in the FP64 GPU job. The positional selector defaults to CPU.
  Use `Evaluate` with a neighbor list and `PairGaussianCoul`. Positive
  inverse widths must remain finite and positive in CUDA force precision.
  See `cuda-gaussian-coul-python/v619both.jsonl` for 23 analytic checks
  per backend including self-energy cases.
- **Anisotropic relaxation** · `cell-aniso`. Set
  `d=regressions/minimizer/cell-relax`, enable pipefail and use one OpenMP
  thread. Run `python -B "$d/replay_python.py" --device cuda | grep -v '^\[' | python -B "$d/check.py" --python`
  in the GPU job and use `--device cpu` on testbox. Keep
  `AnisotropicCellRelax(relax_z=False)` independent of the
  `StressConverged` choice of `check_z`. See
  `cuda-anisotropic-relax-proof/verify-e372.jsonl` for 12 OpenMM and
  analytic checks.
- **Harmonic PIMD** · `md.pimd`. Import `Pimd` from `atomiverse.path`.
  Run `python -B regressions/path/pimd/check_harmonic.py --device cpu`
  and repeat with `--device cuda` in the GPU job. Check continuation
  and all four 4,096-seed ensembles against the analytic pins. Local
  PILE has separate CPU evidence. See `cuda-pimd/verify-6dc768230.jsonl`.

## Round 34 replays

Look up CPU and CUDA separately by ID in the [product catalogue](#backend-lookup).
The evidence below covers the named calls only. Paths start at the
[evidence root](#landed-on-dev) before the slug. Use the staged package
above and run pytest from the copied Python tree.

- **PME** · `longrange.pme`. Run
  `python -B regressions/longrange/ewald-pme/replay.py --cuda` for CPU and
  CUDA Evaluate and zero-step MD against LAMMPS direct Ewald. For the bulk
  CUDA MD comparison keep `md.set_pressure_series(os.devnull, every=1, epsilon_ev=1.0, direction=0)`
  in `benchmarks/compare/pme-proof/run.py`. Removing it yielded six zero
  virials. See `pme-proof/verify-255221eb5/results.jsonl`.
- **Polarized PW** · `dft.pw.periodic`. On CPU set
  `d=regressions/pw/empty-spin` and run
  `python -B "$d/replay.py" "$d/pins/pbe-mp-pair-mesh-0.04/pin.json"`.
  Keep the adjacent QE input. Check magnetization as well as energy,
  forces and stress to catch convergence to the wrong spin state.
  See `pw-pbe-empty-seed-final-bands/frozen.jsonl` for the separate
  frozen-band checks. CUDA requires separate verification.
- **Thermal GFN1** · `semiempirical.gfn1.fermi`. Run
  `python -B -m pytest tests/test_semiempirical.py -k gfn1` with the CUDA
  extension for both devices. Pass `electronic_temperature` in kelvin.
  From `regressions/semiempirical/gfn1-xtb` run
  `python -B check_thermal.py /path/to/thermal_cuda /path/to/thermal_cpu`
  in that order for the 16 xtb 6.8.0 pins. See
  `gfn1-fermi/verify-486de0e5d-r7.jsonl`. Benchmark migration is separate.
- **Morse bond counts** · `forcefield.bond-morse`. Run
  `python -B regressions/forcefield/bond-morse/proof.py` for CPU Evaluate
  and MD against LAMMPS. The C++ count boundary probe is recorded in
  `bond-morse-count-bounds/b4dad66bd-evaluate.log` alongside
  `b4dad66bd-cpu.jsonl`. This replay covers CPU only.
- **Dilute PBE** · [DFT](../../../../docs/roadmap/dft.md). Run
  `python -B -m pytest tests/test_xc.py -k evaluate_xc`. Compare CPU
  `xc.evaluate_xc("PW86PBE", *point)[4]` and the PBE mixed derivative
  with LibXC 7.2.2. The CUDA spin-grid API does not expose this point
  call. See `xc-pbe-dilute-vsigma/verification.jsonl`.
- **Charging work** · `electrodes.electrode-charge-work`. Run
  `python -B -m pytest tests/test_charging_work.py` with the CUDA extension.
  Match `ChargingWork(types, volts, device=device)` to the CPU or CUDA
  Evaluate or MD driver in metal units. Check MetalWalls equation (6),
  gauge shifts and unchanged forces. See
  `cuda-charging-work-python/verify6adeff.jsonl`.

## Round 35 replays

Resolve each ID for both backends using [backend lookup](#backend-lookup)
in the product checkout. Evidence paths start at the parent of the slug
in [Landed on dev](#landed-on-dev). Use the staged Python package.
The first table records CPU runs only. It makes no CUDA claim.

| Catalogue ID | Public replay and checks | Evidence |
| --- | --- | --- |
| `md.fix-lineforce`, `md.fix-planeforce` | Run `python benchmarks/compare/force_projection/replay.py` for LAMMPS first-kick and type selection checks. The control adds `--swap`. | `force-projection/03912162e.jsonl` |
| `forcefield.pair-table` | Use `benchmarks/compare/pair-table/replay.py` for Evaluate and MD. Keep the independent radial-force column from LAMMPS. | `tabulated-pair/verify-c76d357.jsonl` |
| `forcefield.tersoff` | Run `OMP_NUM_THREADS=1 python -m benchmarks.compare.tersoff-lammps.compare` against LAMMPS. Exercise MD registration as well as Evaluate. | `tersoff/verify-md.jsonl` |
| `dft.gpw.periodic` | Use `benchmarks/periodic/gpw_uks_python.py` for Γ UKS. Check signed `result.mulliken_spin` and the H₃ forces against CP2K. | `gpw-uks-python/verify.out` |
| `dft.uks.energy`, `dft.uks.gradient` | Use `benchmarks/scf/dft.py` for PBEsol. Check the 23-atom OH chain against PySCF with 40α and 39β and compare spin squared. | `pbesol-oh-chain-state/results.jsonl` |
| `multiscale.oniom-three` | Use `regressions/multiscale/oniom_three/compare.py` with nested Frame masks. Check signed cap forces against PySCF and OpenMM. | `oniom-three/verify411.command` and `verify411.ref` |
| `post-hf.casscf.energy` | Check the water dimer with the multireference replay under `regressions/scf/`. Compare optimized AO density with the tightened PySCF CI pin. | `casscf-water-dimer-convergence/verify-head.jsonl` |
| `excited-states.rhf.cis` | Use `benchmarks/scf/hf.py` for eight roots in each spin channel on both water chains. Compare PySCF spectra and check restart residuals. | `rhf-cis-davidson-restart/verify-acceptance.jsonl` |
| `semiempirical.gfn2` | Use `regressions/semiempirical/gfn2-xtb/public.py` for Gly24 and Gly53 against xtb 6.8.0. Neither chain samples the narrow switching intervals. | `gfn2-long-chain-energy/verify.log` |
| `hf.uhf.energy` | Use `regressions/scf/uhf/oh-chain/compare.py` with spherical MINAO and matching PySCF mixing to select the same determinant. | `uhf-oh-chain-state-selection/recheck.log` |
| `dft.pw.blyp` | Run `python -m benchmarks.periodic.pw_python --blyp` for QE Fermi–Dirac stress. Include magnetic H₃ and the PBE controls. | `pw-periodic-blyp/verify-39eb7d62.jsonl` |
| `dft.pw.dfpt-mp` | Use `regressions/response/dfpt/mp_gamma.py` for restricted Γ MP1 and Gaussian smearing against QE. Preserve signed occupations. | `pw-dfpt-mp/replay.jsonl` |

### Paired CPU and CUDA evidence

| Catalogue ID or roadmap section | Public replay and checks | Evidence |
| --- | --- | --- |
| `longrange.ewald-2d` | Run `python regressions/longrange/ewald-2d/ewald-2d.py --device both`. Keep the CUDA MD pressure recorder for all six virials. Regenerate Parry pins with the electronic oracle Python for mpmath. | `cuda-ewald-2d-python/2905be1a5/results.jsonl` |
| `forcefield.angle-charmm` | Run `python regressions/forcefield/angle-charmm/proof.py --cuda` for both Evaluate and MD against LAMMPS. Include zero and nonzero Urey–Bradley coefficients. | `cuda-angle-charmm/ac221ea26.jsonl` |
| [NDDO](../../../../docs/roadmap/semiempirical.md#1-nddo) | Pair the public Python calls with `regressions/semiempirical/nddo_first_stop.cpp`. Check the first qualifying iteration on both backends and use the archived OpenMOPAC pins. SQM supplied timings only. | `cuda-nddo-device-convergence/verify-7d54c1f1e.jsonl` |
| `hf.rhf.energy` | The CUDA eigensolver split adds no capability row. Use the archived `replay.py` beside the results for public RHF against PySCF. The solver now lives in `src/cuda/linalg/`. | `split-src-cuda-scf-eigen-solver-cu/results.jsonl` |

## Round 36 replays

Use the [backend lookup](#backend-lookup) with the IDs below at the product
revision. For rows without a dedicated ID, follow the chapter link. The
tables group the evidence collected this round. Paths in the final column
start at the [evidence root](#landed-on-dev) directly, without `final/`.
Run Python clients from the product root with the matching staged extension.
Launch `TACK_BASE=dev "$R/.tack/deps/merge.sh" check` from the host in the
committed worktree, where `R` is the main checkout. It submits its own jobs.

### CPU and CUDA evidence

| Backend lookup | Public replay and scope | Evidence |
| --- | --- | --- |
| `md.csvr` | Use `MD.set_thermostat(CSVR(...))`. Run `OMP_NUM_THREADS=1 python -m benchmarks.compare.csvr.compare regressions/dynamics/csvr-equilibrium/equilibrium.jsonl` with `--cpu-samples cpu.npz`, then reuse the file with `--device cuda --cpu-samples cpu.npz`. Check whole-system and COM groups, ramps and split runs. | `cuda-csvr-proof/checks.jsonl` |
| `electrodes.classical-polarization-python` | Run `regressions/md/classical-polarization/replay.py --cuda` for signed images, tilted cells and continuation. The orthorhombic limit still applies to FixDfield. | `cuda-classical-polarization-python/verify42.jsonl` |
| `sampling.kmc.clock` | Pass the sibling `pin.jsonl` and then `cpu` or `cuda` to `regressions/mc/kmc-clock-proof/replay.py`. Check absolute waiting times as well as channel frequencies. | `cuda-kmc-clock-proof/verify7cb55.jsonl` |
| `dft.gpw.periodic` | Follow the CP2K cases in `benchmarks/periodic/bench_gpw.py` and the recorded native commands. CPU covered 28 cases and CUDA 27. Check the 16 termination guards separately. Python `gpw.GpwDft` covers CPU. | `cuda-gpw-resident-control/54da4baec-verify.jsonl` |
| `md.rattle` | Run `regressions/dynamics/rattle/replay.py --paired` for all 526 LAMMPS states, including off-manifold startup and continuation. Both backends now pass. | `cuda-rattle-proof/verify-f6e010ab4.jsonl` |
| `forcefield.mie-cut` | Run `benchmarks/compare/mie-cut/replay.py --cuda` with `MieCut` through Evaluate and MD for 24 LAMMPS cases. | `cuda-mie-cut/verify941.jsonl` |
| [L-BFGS](../../../../docs/roadmap/optimization.md) | Run `regressions/minimizer/lbfgs-stationary-roundoff/replay.py --device cuda` and repeat with `cpu`. Require unchanged coordinates and force convergence at iteration two. | `cuda-lbfgs-stationary-roundoff/verify-a6ce1d3.jsonl` |
| `normal-modes` | Run `regressions/response/vibrations/check_cartesian.py` with `cpu` and `cuda` separately. Pass the two output files back to the script in that order to check `Hessian(device=device).run_from_cartesian(frame, matrix)` and degenerate subspaces. | `cuda-normal-modes-live/verify-2581038db.jsonl` |
| `multiscale.qeq-population` | Run `regressions/multiscale/qeq_population/check.py --device cuda` and repeat with `cpu`. Check the total charge after `QEq.run` and exercise the charged Frame through Evaluate separately. | `cuda-qeq-population/verify-4bb6e90f4.jsonl` |
| `hf.uhf.energy`, `excited-states.uhf-tda` | Use `scf.UHF` and `scf.CudaUHF` with separate alpha and beta populations. Compare both spin channels to PySCF and retain the O₂ and water TDA checks. | `cuda-uhf-device-convergence/verify-139ac9a.jsonl` |
| [ik PPPM](../../../../docs/roadmap/force-fields.md) | Follow `regressions/longrange/pppm/REFERENCE.md` to build both witnesses. Run `python -m regressions.longrange.pppm.replay ./cpu_pppm`, save the JSON records, then repeat with `./cuda_pppm cpu.jsonl`. Request `press` in CUDA thermo for MD virials. | `cuda-pppm-python/verify-1eb.jsonl` |

### CPU evidence

| Backend lookup | Public replay and scope | Evidence |
| --- | --- | --- |
| `forcefield.bond-table` | Run `regressions/forcefield/bond-table/proof.py` with `atomiverse.potentials.bond.Table` through Evaluate and MD. Keep the independent LAMMPS force column. | `tabulated-bond/verify-stdout.log` |
| `sampling.wang-landau` | Run `regressions/mc/wang-landau/replay.py` without limiting it to deterministic cases. Check the midpoint bin and all 64 density estimates after `MC.set_wang_landau`. | `wang-landau/verifyresults.jsonl` |
| `dftb2-k-pin` | Run `regressions/semiempirical/dftb2/dftb2_carbon.py`. Match DFTB+ 26.1 GEN length conversion before comparing the displaced 512-carbon cell. | `dftb2-carbon-energy/verify-924933c3a.jsonl` |
| `dft.rks.energy`, `dft.uks.energy`, `dft.rks.gradient`, `dft.uks.gradient` | Run the adapter example in `regressions/scf/pw92/REFERENCE.md`. Standalone molecular correlation uses LibXC `LDA_C_PW` (12). The modified coefficients are a control. | `mol-pw92/verify.jsonl` |
| `md.smd-cvel` | Run `benchmarks/compare/smd-cvel/replay.py` with `FixSMD` and `mode="cvel"`. Check group masks, periodic crossings and continued work against LAMMPS. | `smd-cvel/verified.jsonl` |
| `sampling.generalized-reptation` | Pass the compiled sibling `trace.cpp` executable to `regressions/mc/generalized-reptation/replay.py`. Check OpenMM bending energies and exact rollback for `GeneralizedReptationMove`. | `generalized-reptation/verify.stdout` |
| `excited-states.cvs-eom-ip-ccsd` | Run `regressions/scf/eom-cc/cvs-ip/check.py` for `scf.CCSD(rhf).cvs_eom_ip_ccsd(frame, n_core, n_states)`. Include the full-space limit among the PySCF checks. | `cvs-eom/head-2b2d5d7.jsonl` |
| `electrodes.ewald-2d` | Run `regressions/md/electrode-ewald-2d/replay.py`. Select the open-z solver with `ConstPotBO(eta, alpha, cutoff, accuracy)`. There is no `electrostatics` keyword. | `electrode-ewald-2d/facba8534.jsonl` |
| `forcefield.wall.morse` | Run `regressions/forcefield/wall-morse/replay_python.py` for `FixWallMorse` through Evaluate and MD against 44 LAMMPS cases. | `wall-morse/verify.log` |

## Round 38 replays

Read both backend fields and scope by ID with the [backend lookup](#backend-lookup).
The tables describe which public calls these receipts exercised. Apply paths
to the product checkout. Evidence paths start at the [evidence root](#landed-on-dev)
directly under each slug, without a `final/` subdirectory. Use the staged
extension with the explicit virtual environment interpreter above.

### Paired CPU and CUDA evidence

For clients with `--device`, run once per device. For optional CUDA arguments,
run the default invocation first. Keep the same inputs on both backends.

| Catalogue ID | Client and observable | Evidence |
| --- | --- | --- |
| `optimization.steepest-descent` | Run `regressions/minimizer/sd/replay.py --device cuda` for capped and uncapped Minimize. Check fixed-anchor reactions and stopping indices against 13 OpenMM states. | `cuda-cpu-sd/verify-5fa197928.jsonl` |
| `forcefield.bond-fene-expand` | Run `benchmarks/compare/bond-fene-expand/replay.py --device cuda` for typed Evaluate and MD, including periodic bonds and extension guards. | `cuda-bond-fene-expand/final-c5ad79329.jsonl` |
| `dft.gpw.d2` | Compile the sibling `cpu.cpp` as C++ and CUDA, then run `regressions/gpw/d2/check.py CPU_CLIENT CUDA_CLIENT` against CP2K 2026.2. Retain D2 on and off controls. The repaired catalogue entry supersedes the reverted copy. | `gpw-d2/verify-d045c0058.jsonl` |
| `md.spring-self` | Run `benchmarks/compare/spring-self/replay.py --cuda`. Check tag permutations separately from pressure recording, plus crossings and split runs. | `cuda-spring-self/verify-464a233c1.jsonl` |
| `forcefield.angle-fourier` | Run `regressions/forcefield/angle-fourier/proof.py --device cuda`. Compare each driver's coefficient controls to its own baseline for the eleven LAMMPS cases. | `cuda-angle-fourier/verify-5d1df276.jsonl` |
| `electrodes.charge`, `electrodes.capacitance-fluctuation` | In `regressions/md/electrode-observables/`, pipe `pin_electrode_capture.py` into `check_electrode_capture.py --device both` with pipefail. Check retained histories before molpy covariance and capacitance. | `cuda-electrode-capture/verify-c8db7c3c2.jsonl` |
| `forcefield.lj-pme` | Pass positional `cuda` to `regressions/longrange/lj-pme/lj-pme-proof.py`. Select virial thermo keywords explicitly for deforming MD. Check all three mixing rules. | `cuda-lj-pme-python/verified-head.jsonl` |
| `longrange.ewald` | Run `regressions/longrange/ewald/replay.py --cuda`. Preserve the charged-cell diagonal background corrections and tilted-cell mode coverage. | `cuda-ewald-proof/verify-567f7c088.jsonl` |
| `optimization.path.fixed-image-simplified-string` | Run `regressions/path/chain-of-states/replay_string_openmm.py --cuda`. Import `CudaStringMethod` from `atomiverse.path`. Passing a device keyword to `StringMethod` raises TypeError. Check projected forces on coupled images. | `cuda-string-method-python/verify-e69ecd51f.jsonl` |
| `cell-joint` | Run `regressions/minimizer/cell-relax/replay_python.py --device cuda` for joint isotropic Minimize. Compare termination exactly and pass its printed records through `grep -v '^\['` into the sibling `check.py --python`. | `cuda-joint-relax-proof/verify-c1c7e58.jsonl` |

### CPU evidence

| Catalogue ID or roadmap | Client and observable | Evidence |
| --- | --- | --- |
| `forcefield.sdk-pair` | Use `benchmarks/compare/sdk-pair/replay.py` for SDK 9–6 cross coefficients, cutoffs, shifts and bonded weights against 14 LAMMPS pins. | `sdk-pair/replay.jsonl` |
| `dftb3-ewald` | Use `regressions/semiempirical/dftb3/ewald.py` and sibling `dampxh.py`. Match DFTB+ EwaldTolerance of 1e-13 on replicated cells. | `dftb3-ewald/verify-479729838.jsonl` |
| `optimization.basin-hopping` | Use `regressions/minimizer/minima-hopping/replay.py` for prescribed velocities, escape counts and rollback. Include the isolated LJ cluster. | `minima-hopping/verified-f445a686.jsonl` |
| `dft.delta_ks` | Use `regressions/scf/uks/delta-ks/replay.py` for frozen IMOM occupations, root selection and PySCF energies. | `delta-ks/verify-6623f2a83.jsonl` |
| `post-hf.ump2.energy`, `post-hf.romp2.energy` | Run pytest on `python/tests/test_hf_bindings.py -k mp2_open_shell`. Give `scf.MP2` a UHF or ROHF reference. Match the archived ROMP2 convention with PySCF `exclude_t1=True`. | `open-shell-mp2-python/verify8d87520.jsonl` |
| `multiscale.qmmm-opt` | Run `regressions/multiscale/qmmm_opt/compare.py` for local Minimize. Check projected link forces at all seven PySCF/OpenMM geometries. | `qmmm-opt/verification-verify.jsonl` |
| `hf.damping` | Compare RHF forces at damping 0 and 0.1 against `regressions/scf/rhf/damping/forces.jsonl`. Keep the ONIOM force check at 2.9038093348173555 eV/Å. | `rhf-damped-gradient-consistency/verification.jsonl` |
| `excited-states.cvs-tddft`, `excited-states.rew-tddft` | Run `regressions/scf/tddft/cvs-rew/replay.py` for both selectors, empty windows and full-space recovery against PySCF. | `cvs-td/verification-025b4c765.jsonl` |
| `semiempirical.dftb2.fermi` | Run `regressions/semiempirical/dftb2/fermi.py` and check Mermin free energy, entropy and analytic forces against DFTB+. | `dftb-fermi/verify-04adf46-485c3481.jsonl` |
| `pw-same-element-species` | Use `python/tests/test_pw_same_element_species.py` with uint64 `atoms.pw_species`. Reorder and reassign providers before checking QE energies, forces and stress. | `pw-same-element-species/public-head.jsonl`, `pw-same-element-species/qe-head.jsonl` |
| `optimization.path.eigenvector-following-ts` | Use `regressions/path/ef-ts/replay.py` for `EigenvectorFollowing.run` mode crossing, rejected steps, fixed coordinates and wrong-index controls. Check Minimize registration in `python/tests/test_eigenvector_following.py`. | `ef-ts/verify-d4c1e849-independent.jsonl` |
| `hf.diis` | Replay both chain rows from `benchmarks/scf/hf.py` with `tools/pyscf_oracle/pin_rhf_cdiis_chain.py`. Use the chain oracle's EVD driver for DIIS. These 147 energy comparisons do not certify long-chain force pins. | `rhf-cdiis-displaced-chain/vresults.jsonl` |
| `md.rattle` | Add `regressions/dynamics/rattle/curved_chain.py` to the 526-state LAMMPS replay. Compare the 601-atom open arc with the analytic velocity projection. | `rattle-curved-chain-velocity/de99412f9a9ba8e938ce90283b5aa280640835bb.jsonl` |
| `forcefield.zbl` | Use `benchmarks/compare/zbl/replay.py` for both drivers, including the outer switching boundary and periodic mixture. | `zbl/verify-62eb58705.jsonl` |
| `cbmc-growth`, `cbmc-endpoint` | Pass sibling `moving-tree.jsonl` to `regressions/mc/cbmc/moving_tree_replay.py`. Check downhill acceptance, rejection rollback and fixed endpoints separately from stationary OpenMM cases. | `cbmc-moving-tree/head-results.jsonl` |
| [Screened Coulomb](../../../../docs/roadmap/force-fields.md) | Supply full LAMMPS vectors per `regressions/longrange/coul-long-real/REFERENCE.md` to its `replay.py`. Compact records omit forces. Separate native erfc rounding from the matched comparison. CUDA bulk PPPM force parity remains open. | `coul-long-real-reference/verify-607e83fa8.jsonl.gz` |
| [pw-mp-density-boundary](../../../../docs/roadmap/dft.md) | Give `regressions/pw/empty-spin/replay.py` each MP1 pin.json and pass the compiled probe and pin to its sibling checker. Preserve signed minority populations. CUDA test execution alone does not qualify MP1. | `pw-mp1-extreme-tails/verify.jsonl` |

The DFT benchmark test split at `3612beaf` was handed over. Its
`split-tests-benchmarks-test-dft-benchmarks-py/pytest.jsonl` records the
28 pytest cases. It has no backend capability claim.
