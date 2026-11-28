import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def build_manifest(table_path, cohort, target, output_dir):
    df = pd.read_csv(table_path)

    subject_col = "PTID" if cohort == "adni" else "subject_id"

    required = [
        subject_col,
        "image_path",
        "scan_date",
        target
    ]

    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Missing columns in {cohort}: {missing}")

    df["scan_date"] = pd.to_datetime(df["scan_date"], errors="coerce")
    df[target] = pd.to_numeric(df[target], errors="coerce")

    if df[subject_col].isna().any() or df["scan_date"].isna().any():
        raise ValueError(f"Missing subject IDs or scan dates in {cohort}.")

    if df.duplicated([subject_col, "scan_date"]).any():
        raise ValueError(f"Duplicate subject/date pairs in {cohort}.")

    labelled = df[df[target].notna()].copy()

    if not labelled[target].isin([0, 1]).all():
        raise ValueError(f"Invalid binary labels in {cohort}: {target}.")

    targets = labelled.sort_values("scan_date").groupby(
        subject_col, group_keys=False
    ).tail(1)

    records = []

    for target_row in targets.itertuples(index=False):
        subject_id = getattr(target_row, subject_col)
        target_date = target_row.scan_date
        label = int(getattr(target_row, target))

        history = df[
            (df[subject_col] == subject_id)
            & (df["scan_date"] <= target_date)
        ].sort_values("scan_date")

        for index, visit in enumerate(history.itertuples(index=False), start=1):
            image_path = Path(visit.image_path)

            if not image_path.is_file():
                raise FileNotFoundError(f"MRI file not found: {image_path}")

            volume = np.load(image_path, mmap_mode="r")

            if volume.shape != (136, 136, 136):
                raise ValueError(
                    f"Invalid MRI shape {volume.shape}: {image_path}"
                )

            records.append({
                "cohort": cohort,
                "target": target,
                "subject_id": subject_id,
                "target_date": target_date.strftime("%Y-%m-%d"),
                "label": label,
                "sequence_index": index,
                "sequence_length": len(history),
                "scan_date": visit.scan_date.strftime("%Y-%m-%d"),
                "image_path": str(image_path.resolve()).replace("\\", "/")
            })

    manifest = pd.DataFrame(records)

    output_path = output_dir / f"{cohort}_{target}_manifest.csv"
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(output_path, index=False)

    subject_labels = targets[target].astype(int)

    print(f"\n{cohort.upper()} - {target.upper()}")
    print("Subjects:", len(targets))
    print("MRI visits:", len(manifest))
    print("Class distribution:")
    print(subject_labels.value_counts().sort_index().to_string())
    print("Sequence lengths:")
    print(
        manifest.groupby("subject_id").size()
        .value_counts().sort_index().to_string()
    )
    print("Missing MRI files: 0")
    print("Manifest:", output_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tables",
        default="Data_small_136/tables"
    )
    parser.add_argument(
        "--output",
        default="Data_small_136/manifests"
    )
    args = parser.parse_args()

    tables_dir = Path(args.tables)
    output_dir = Path(args.output)

    for cohort in ["adni", "oasis2"]:
        table_path = tables_dir / f"{cohort}_visits.csv"

        if not table_path.is_file():
            raise FileNotFoundError(table_path)

        for target in ["progress", "conv"]:
            build_manifest(
                table_path,
                cohort,
                target,
                output_dir
            )

    print("\nAll manifests created successfully.")


if __name__ == "__main__":
    main()
