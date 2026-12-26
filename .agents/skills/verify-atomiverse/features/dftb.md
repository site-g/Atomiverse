# Cluster water and TD-DFTB

[State](README.md) · [SCC pin](../../../../regressions/semiempirical/dftb2/REFERENCE.md)

Follow [Launch through Cleanup](../SKILL.md#launch) for the CPU command
`DFTB2(DftbSkSet.mio).run(frame)`. Require Frame energy within 0.05 eV of
DFTB+ 24.1's −110.9590 eV for isolated neutral water in a 20 Å box.
Use explicit cluster boundaries. This verifies only the SCC energy.

For the excitation check build SEMIEMPIRICAL and PYTHON. In the item testbox
job use the staged extension for the consumer and DFTB+ 26.1 for the pin.

```bash
set -eo pipefail
oracle=/mdata/lijichen/molcrafts/Atomiverse/.tack/oracles/electronic
PATH="$oracle/bin:$PATH" python tools/tb_oracle/pin_td_dftb.py \
  --sk-dir "$oracle/dat/slko/mio-1-1" \
  --case tools/tb_oracle/inputs/dftbplus/td_dftb_h4 \
  --case tools/tb_oracle/inputs/dftbplus/td_dftb_h2o \
  --channels singlet triplet --roots 2 |
  /opt/atv-venv/bin/python regressions/semiempirical/td-dftb/public.py
```

Require all four deck/channel pairs from `method.td_casida(frame, 2, channel)`.
Compare both roots and gaps within 1e-4 eV, strengths within 1e-6 and
negative population changes within 1e-6 e of gross charges. Keep the dark
root. Repeat with different box lengths at fixed Cartesian positions to
detect unintended periodic images.
