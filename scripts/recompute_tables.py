"""Recompute all 15 supplementary CSVs from a frozen study archive."""

import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
from contract import FOLD, MODELS, TABLES, read_tables
import score
import statistics_core
import summaries
import runtime


def build(inputs):
    pred, folds, genetics = score.score(inputs)
    print("Validated outer predictions, training membership and paired weights.", flush=True)
    pairs, intervals, draws, trait_ci = statistics_core.compute(pred, folds, MODELS)
    assert len(pairs) == 280 and pairs.groupby(["CV", "Metric"]).size().eq(28).all()
    assert (pairs.Test_Pairs + pairs.Zero_Pairs).eq(22).all()
    print("Computed 280 contrasts and their cluster bootstrap intervals.", flush=True)
    calibration = score.calibration(inputs, pred)
    pc_folds = score.sensitivity(inputs, pred)
    cohorts, traits = score.describe_cohorts(inputs, pred, genetics)
    genetic_traits, bands = score.genetic_summary(pred, genetics, folds)
    datasets, inventory = summaries.study_population(cohorts, traits, genetics, genetic_traits)
    overall, trait_results, dataset_results, archive = summaries.performance(
        folds, trait_ci, calibration, intervals, bands, genetics, cohorts
    )
    summaries.match(genetics, draws.rename(columns={"Test_Size": "N_Test"}), FOLD, ["N_Test"])
    fold_info = genetics.merge(draws.drop(columns="Test_Size"), on=FOLD, validate="1:1")
    pc_table, other_pc = summaries.sensitivities(pc_folds, folds, cohorts)
    deployment, repetitions, search, timing = runtime.build(inputs, folds)
    return [
        datasets,
        overall,
        inventory,
        trait_results,
        dataset_results,
        pairs,
        bands,
        fold_info,
        pc_table,
        deployment,
        repetitions,
        search,
        timing,
        other_pc,
        archive,
    ]


def compare(actual, reference):
    """Check every field, including structural dashes, using each table's natural key."""
    largest = 0
    for n, (_, _, key, columns) in TABLES.items():
        x, y = [d[n].set_index(key).sort_index() for d in (actual, reference)]
        assert (x.index == y.index).all(), n
        maximum = 0.0
        for col in x:
            a, b = x[col], y[col]
            if (a.astype(str) == b.astype(str)).all():
                continue
            assert (a.eq("—") == b.eq("—")).all(), (n, col)
            keep = a.ne("—")
            err = np.max(np.abs(a[keep].to_numpy(float) - b[keep].to_numpy(float)))
            assert err < 1e-12, (n, col, err)
            maximum = max(maximum, err)
        print(f"S{n}: {len(x)} rows x {len(columns)} columns, max abs error {maximum:.5g}")
        largest = max(largest, maximum)
    print(f"All 15 tables matched. Maximum absolute difference {largest:.6g}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs", type=Path, required=True, help="Directory of study Parquet files"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New directory for the 15 CSV files"
    )
    parser.add_argument("--reference", type=Path, help="Optional directory of published CSV files")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory.")
    with threadpool_limits(limits=1):
        data = build(args.inputs)
    assert len(data) == len(TABLES)
    args.output.mkdir(parents=True, exist_ok=False)
    for i, frame in enumerate(data, 1):
        name, count, key, columns = TABLES[i]
        assert len(frame) == count and not frame.duplicated(key).any(), name
        assert set(frame) == set(columns) and not frame.isna().any().any(), name
        frame[columns].to_csv(
            args.output / name, index=False, encoding="utf-8-sig", lineterminator="\n"
        )
    actual = read_tables(args.output)
    if args.reference:
        compare(actual, read_tables(args.reference))
    print("Validated 15 tables in", args.output)


if __name__ == "__main__":
    main()
