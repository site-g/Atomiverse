"""Print the molecular UKS LSDA energy and grid reference as JSON Lines."""

import json

import pyscf

from benchmarks.scf.bench_uks import SPEC
from benchmarks.scf.dft import pyscf_adapter

if __name__ == "__main__":
    row = next(r for r in SPEC.rows if r.id == "uks.lsda.sto3g.energy")
    oracle = next(p for p in row.participants if p.id == row.reference)
    for system in row.systems:
        result = pyscf_adapter(row, system, oracle, 8)()
        record = {
            "program": "PySCF",
            "version": pyscf.__version__,
            "row": row.id,
            "system": system.model_dump(mode="json"),
            "model": row.model,
            **result,
        }
        print(json.dumps(record, allow_nan=False), flush=True)
