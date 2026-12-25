# Minimizer control

These three checks exercise the public surface involved in
`cuda-minimizer-resident-control`. Read CPU and CUDA state from the linked
rows in [Optimization](../../../../docs/roadmap/optimization.md).
[The capability catalogue](../../../../benchmarks/roadmap.toml) has no
minimizer IDs at this revision. Use its cpu and cuda fields when matching
entries appear. Keep algorithm availability separate from device residency.

| Feature | Roadmap row | Standalone target |
| --- | --- | --- |
| [FIRE](fire.md) | FIRE | verify_fire |
| [Fletcher–Reeves](fr.md) | Fletcher–Reeves CG | verify_fr |
| [Frozen atoms](fixed.md) | Fixed Cartesian atoms | verify_fixed |

Use the [Launch and Doctor instructions](../SKILL.md) first. CUDA commands
assume the unpacked job environment. All cases use metal units and FP64.
