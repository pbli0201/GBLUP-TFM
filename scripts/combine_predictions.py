"""Align point estimates from the three prediction environments for one trait and protocol."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from contract import BASE, DIRECT, MODELS


def combine(classical, pfn, icl):
    """Require shared test rows, fold assignments, phenotype scale and GBLUP predictions."""
    keys = ["Row", "OuterFold"]
    common = ["Target", BASE, "h2"]

    def read(path, cols):
        frame = pd.read_csv(
            path, encoding="utf-8-sig", usecols=keys + common + cols, float_precision="round_trip"
        )
        if frame.Row.duplicated().any() or set(frame.OuterFold) != set(range(5)):
            raise ValueError("Each individual must occur once across five folds.")
        if not np.isfinite(frame.to_numpy(float)).all():
            raise ValueError("All predictions and keys must be finite.")
        return frame.set_index(keys, verify_integrity=True).sort_index()

    data = read(classical, MODELS[1:4])
    for model, path in zip(DIRECT, (pfn, icl), strict=True):
        coupled = "GBLUP-" + model
        partner = read(path, [model, coupled, "Weight"])
        if len(data) != len(partner) or not (data.index == partner.index).all():
            raise ValueError("Make sure the input rows and outer folds match.")
        if not np.allclose(data[common], partner[common], rtol=1e-7, atol=1e-8):
            raise ValueError("Check targets, batch adjustment and genomic predictions.")
        w = partner.Weight
        if not w.between(0, 1).all() or not w.groupby(level="OuterFold").nunique().eq(1).all():
            raise ValueError("Each outer fold needs one bounded weight per coupled model.")
        expected = partner[BASE] + w * (partner[model] - partner[BASE])
        if not np.allclose(expected, partner[coupled], rtol=0, atol=1e-8):
            raise ValueError("Coupled predictions disagree with the recorded weights.")
        data[model] = partner[model]
        data[coupled] = partner[coupled]
        data["Weight_" + coupled] = w
    return data[["Target", *MODELS, "h2", *["Weight_GBLUP-" + m for m in DIRECT]]].reset_index()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("classical", "pfn", "icl", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    args = p.parse_args()
    data = combine(args.classical, args.pfn, args.icl)
    data.to_csv(args.output, index=False, mode="x", encoding="utf-8-sig", lineterminator="\n")
    print(f"Aligned {len(data)} rows and {len(MODELS)} models.")


if __name__ == "__main__":
    main()
