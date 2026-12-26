# Public replays

Read the linked CPU and CUDA columns at the product revision under test.
Use [benchmarks/roadmap.toml](../../../../benchmarks/roadmap.toml) by capability
ID. Where no exact ID exists, follow the named method row in docs/roadmap.
Check the binding separately. A C++ entry alone says nothing about Python.

| Replay | State source | Product branch for item commands |
| --- | --- | --- |
| [Cluster SCC and response](dftb.md) | [DFTB2 (SCC)](../../../../docs/roadmap/semiempirical.md#L48), [TD-DFTB](../../../../docs/roadmap/excited-states.md#L51) | autodev/td-dftb-pin |
| [LJ-PME](lj-pme.md) | [forcefield.lj-pme](../../../../benchmarks/roadmap.toml#L4) | autodev/lj-pme-python |
| [Umbrella torsions](umbrella.md) | [Umbrella (Dihedral)](../../../../docs/roadmap/sampling.md#L33) | autodev/umbrella-python |
| [KS Hessians](ks.md) | [RKS / UKS Hessian](../../../../docs/roadmap/dft.md#L896) | autodev/ks-hessian-python |
| [Open-shell MP2](ump2.md) | [UMP2](../../../../docs/roadmap/post-hf.md#L17) | decisions/speed-cuda-ump2 |

Only the [local launch](../SKILL.md#launch) uses prebuilt wheels. Run other
commands at the indicated branch's existing root after building that HEAD.
Read the case's REFERENCE.md there. Branch clients may be absent from dev.
A missing entry point or an empty run gives no evidence.
