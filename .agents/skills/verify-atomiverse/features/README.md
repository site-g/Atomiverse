# Minimizer control

These three checks exercise the public surface involved in
`cuda-minimizer-resident-control`. Read CPU and CUDA state from the linked
rows in [Optimization](../../../../docs/roadmap/optimization.md).
Use `molci roadmap find FIRE`, `molci roadmap find Fletcher` or
`molci roadmap find "Fixed Cartesian atoms"` for machine-readable status.
[benchmarks/roadmap.toml](../../../../benchmarks/roadmap.toml) tracks
benchmark coverage separately from these three method rows.
Keep algorithm availability separate from device residency.

| Feature | Roadmap row | Standalone target |
| --- | --- | --- |
| [FIRE](fire.md) | `optimization/fire` | verify_fire |
| [Fletcher–Reeves](fr.md) | `optimization/fletcher-reeves-cg` | verify_fr |
| [Frozen atoms](fixed.md) | `optimization/fixed-cartesian-atoms` | verify_fixed |

Use the [Launch and Doctor instructions](../SKILL.md) first. CUDA commands
assume the unpacked job environment. All cases use metal units and FP64.
