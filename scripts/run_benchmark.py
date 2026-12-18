"""Predict one trait for one cohort. Keep all user inputs and outputs outside the repo."""

import argparse
import csv
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from threadpoolctl import threadpool_limits
from gblup_tfm import cross_validate
from gblup_tfm.classical import MODELS
from gblup_tfm.seeds import model_seeds
from gblup_tfm.distributions import LEVELS, native_quantiles


def foundation(model, path):
    """Build a fresh fold-local regressor with a user-supplied checkpoint."""
    if not path or not path.is_file():
        raise FileNotFoundError("Provide a trusted local checkpoint with --checkpoint")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Foundation inference requires CUDA and BF16 support")
    torch.set_num_threads(4)
    torch.set_autocast_dtype("cuda", torch.bfloat16)
    if model == "TabPFN-3.5":
        # The upstream numeric path imports a table reporter it never calls.
        # Defer its optional renderer without changing any estimator.
        from importlib.machinery import PathFinder
        from importlib.util import LazyLoader

        class DeferReports:
            @staticmethod
            def find_spec(fullname, path, target=None):
                if fullname == "skrub._reporting._plotting":
                    spec = PathFinder.find_spec(fullname, path)
                    spec.loader = LazyLoader(spec.loader)
                    return spec

        sys.meta_path.insert(0, DeferReports)
        try:
            from tabpfn import TabPFNRegressor as Regressor
        finally:
            sys.meta_path.remove(DeferReports)
        options = dict(n_preprocessing_jobs=1, inference_precision="autocast")
    else:
        from tabicl import TabICLRegressor as Regressor

        options = dict(
            batch_size=1, kv_cache=False, allow_auto_download=False, use_amp=True, use_fa3=False
        )

    def predict(x, y, q, seed, *, return_quantiles=False):
        torch.manual_seed(seed)
        reg = Regressor(
            model_path=path.resolve(), device="cuda", n_estimators=8, random_state=seed, **options
        )
        reg.fit(x, y)
        pred = (
            native_quantiles(model, reg, q)
            if return_quantiles
            else np.asarray(reg.predict(q), dtype=np.float32)
        )
        if getattr(reg, "n_estimators_", reg.n_estimators) != 8:
            raise RuntimeError("Incomplete prediction ensemble")
        return pred

    return predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--model", choices=("GBLUP", "classical", "TabPFN-3.5", "TabICLv2"), default="GBLUP"
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--protocol", required=True, choices=("random", "grouped"))
    parser.add_argument("--clusters", type=int)
    parser.add_argument("--pcs", type=int, choices=(16, 32, 64, 128, 256), default=128)
    parser.add_argument(
        "--trait", required=True, help="Native trait identifier for the seed calculation"
    )
    parser.add_argument(
        "--screen-python", type=Path, help="Python environment with skglm for classical ML"
    )
    parser.add_argument(
        "--distributions", action="store_true", help="Return SDs and native quantiles for random CV"
    )
    parser.add_argument("--cohort", default="cohort")
    parser.add_argument("--seed", type=int, default=20261207)
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix.lower() != ".csv":
        parser.error("Use a new CSV path")
    classical = args.model == "classical"
    use_tfm = args.model in ("TabPFN-3.5", "TabICLv2")
    if use_tfm != bool(args.checkpoint):
        parser.error("Supply --checkpoint exactly when using a foundation model")
    if args.screen_python and (not classical or not args.screen_python.is_file()):
        parser.error("--screen-python requires classical ML and a valid interpreter")
    if args.pcs != 128 and (not use_tfm or args.protocol != "random"):
        parser.error("Alternative PC counts require a foundation model and random CV")
    if args.distributions and (classical or args.pcs != 128 or args.protocol != "random"):
        parser.error(
            "Use --distributions with GBLUP or a foundation model under random CV at 128 PCs"
        )
    with np.load(args.input, allow_pickle=False) as archive:
        allowed = {"dosage", "y", "batch", "seeds", "outer", "inner", "clusters"}
        if set(archive.files) - allowed or not {"dosage", "y"}.issubset(archive.files):
            raise ValueError("Check input keys against the documented format")
        data = dict(archive)
    if args.cohort == "huaxi" and "batch" not in data:
        parser.error("Supply batch labels for Huaxi cattle")
    if args.model != "GBLUP" and "seeds" not in data:
        data["seeds"] = model_seeds(args.cohort, args.trait, args.model)
    predictor = foundation(args.model, args.checkpoint) if use_tfm else None
    clusters = (
        args.clusters if args.clusters is not None else (100 if args.cohort == "huaxi" else 25)
    )
    with threadpool_limits(limits=4, user_api="blas"):
        results = list(
            cross_validate(
                **data,
                predictor=predictor,
                protocol=args.protocol,
                n_clusters=clusters,
                seed=args.seed,
                cohort=args.cohort,
                classical=classical,
                screen_python=args.screen_python,
                pcs=args.pcs,
                distributions=args.distributions,
            )
        )
    names = ["Row", "OuterFold", "Target", "GBLUP", "h2"]
    keys = ["Row", "OuterFold", "y_adj", "GBLUP", "h2"]
    if classical:
        names.extend(MODELS)
        keys.extend(MODELS)
    if use_tfm:
        names.extend([args.model, "GBLUP-" + args.model, "Weight"])
        keys.extend(["direct", "combined", "Weight"])
    if args.distributions:
        names.append("GBLUP_SD")
        keys.append("GBLUP_SD")
        if use_tfm:
            names.append("Coupled_SD")
            keys.append("Coupled_SD")
            names.extend(f"Q{level:.3f}" for level in LEVELS)
    with args.output.open("x", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(names)
        for fold in results:
            if classical:
                print(f"Outer fold {fold['OuterFold']}", fold["Selections"])
            fields = [fold[key] for key in keys]
            if args.distributions and use_tfm:
                fields.extend(fold["Quantiles"].T)
            writer.writerows(zip(*np.broadcast_arrays(*fields)))
    print(f"Scored {sum(len(f['Row']) for f in results)} observations in five outer folds")


if __name__ == "__main__":
    main()
