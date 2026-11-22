"""Dump the dense matrices behind benchmarks/spd_map.py for a few configurations (diagnostics).

    TORCH_COMPILE_DISABLE=1 bash docker/run_local.sh python benchmarks/spd_dump.py 200:0.15 300:0.25
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from benchmarks.spd_map import Assembler, make_config

OUT = "artifacts/spd_diag"


def main():
    gap = float(os.environ.get("SPD_GAP", "0.05"))
    asm = Assembler()
    for spec in sys.argv[1:]:
        extra = {}
        if spec.endswith(".npz"):      # a reference case of the accuracy harness: config, forces, velocity
            t = np.load(spec)
            centers = np.ascontiguousarray(t["config"][:, :3])
            extra = {"forces": t["forces"], "velocity": t["velocity"]}
            path = f"{OUT}/truth_{os.path.basename(spec)}"
            seed = -1
        else:
            n, phi = spec.split(":")
            n, phi = int(n), float(phi)
            for k in range(240):
                seed = 100000 * n + 10 * int(round(phi * 1000)) + k
                centers = make_config(n, phi, seed, gap)
                if centers is not None:
                    break
            path = f"{OUT}/N{n}_phi{phi:g}_gap{gap:g}.npz"
        mats = asm.assemble(centers)
        np.savez(path, centers=centers, seed=seed, **extra, **{k: v for k, v in mats.items() if not k.startswith("_")})
        print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
