import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold

from model_3dcnn_brnn import CNN3DBRNN


def load_subject_sequence(rows):
    volumes = []

    for path in rows.sort_values("sequence_index")["image_path"]:
        volume = np.load(path).astype(np.float32)

        if volume.shape != (136, 136, 136):
            raise ValueError(f"Invalid MRI shape: {path}")

        if not np.isfinite(volume).all():
            raise ValueError(f"Non-finite values in MRI: {path}")

        volumes.append(volume)

    array = np.stack(volumes)
    return torch.from_numpy(array[None, :, None])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    torch.set_num_threads(2)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto"
        else args.device
    )

    manifest = pd.read_csv(args.manifest)

    required_columns = {
        "subject_id", "label", "sequence_index",
        "sequence_length", "image_path"
    }

    missing = required_columns - set(manifest.columns)

    if missing:
        raise ValueError(f"Missing manifest columns: {sorted(missing)}")

    if manifest[list(required_columns)].isnull().any().any():
        raise ValueError("Manifest contains missing required values.")

    if not manifest["label"].isin([0, 1]).all():
        raise ValueError("Labels must contain only 0 and 1.")

    subjects = manifest.groupby("subject_id").agg(
        label=("label", "first"),
        label_count=("label", "nunique"),
        sequence_length=("sequence_length", "first"),
        row_count=("sequence_index", "count")
    ).reset_index()

    if (subjects["label_count"] != 1).any():
        raise ValueError("Inconsistent labels within a subject.")

    if (subjects["row_count"] != subjects["sequence_length"]).any():
        raise ValueError("Incomplete subject sequence.")

    for subject_id, rows in manifest.groupby("subject_id"):
        indices = sorted(rows["sequence_index"].astype(int).tolist())

        if indices != list(range(1, len(indices) + 1)):
            raise ValueError(f"Invalid sequence indices: {subject_id}")

        if rows["image_path"].duplicated().any():
            raise ValueError(f"Duplicate MRI path: {subject_id}")

    X = subjects["subject_id"].to_numpy()
    y = subjects["label"].astype(int).to_numpy()

    class_counts = np.bincount(y, minlength=2)

    if class_counts.min() < 2:
        raise ValueError("At least two subjects per class are required.")

    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
        print("GPU memory:", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2), "GB")

    print("Subjects:", len(subjects))
    print("MRI visits:", len(manifest))
    print("Class distribution:", dict(enumerate(class_counts)))
    print("Sequence lengths:")
    print(subjects["sequence_length"].value_counts().sort_index().to_string())

    splitter = StratifiedKFold(n_splits=2, shuffle=True, random_state=args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_predictions = []
    fold_results = []

    for fold, (train_idx, test_idx) in enumerate(splitter.split(X, y), start=1):
        train_ids = X[train_idx]
        test_ids = X[test_idx]

        train_labels = y[train_idx]
        positive_count = int(train_labels.sum())
        negative_count = len(train_labels) - positive_count

        if positive_count == 0 or negative_count == 0:
            raise ValueError("Training fold contains only one class.")

        pos_weight = torch.tensor(
            [negative_count / positive_count],
            dtype=torch.float32,
            device=device
        )

        model = CNN3DBRNN().to(device)

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=args.lr,
            weight_decay=0.001
        )

        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        print(f"\n========== FOLD {fold} ==========")
        print(f"Train: {len(train_ids)} subjects ({positive_count} positive, {negative_count} negative)")
        print(f"Test: {len(test_ids)} subjects")

        for epoch in range(args.epochs):
            model.train()
            order = list(train_ids)
            random.shuffle(order)
            epoch_losses = []

            for subject_id in order:
                rows = manifest[manifest["subject_id"] == subject_id].sort_values("sequence_index")
                x = load_subject_sequence(rows).to(device)
                label = torch.tensor([float(rows["label"].iloc[0])], dtype=torch.float32, device=device)

                optimizer.zero_grad(set_to_none=True)
                logits = model(x)
                loss = criterion(logits, label)
                loss.backward()

                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                epoch_losses.append(loss.item())

                del x, label, logits, loss

            print(f"Epoch {epoch + 1}/{args.epochs} - Loss: {np.mean(epoch_losses):.4f}")

        model.eval()
        fold_predictions = []

        with torch.no_grad():
            for subject_id in test_ids:
                rows = manifest[manifest["subject_id"] == subject_id].sort_values("sequence_index")
                x = load_subject_sequence(rows).to(device)
                probability = torch.sigmoid(model(x)).item()

                fold_predictions.append({
                    "subject_id": subject_id,
                    "fold": fold,
                    "actual": int(rows["label"].iloc[0]),
                    "probability": probability,
                    "predicted": int(probability >= 0.5)
                })

                del x

        predictions = pd.DataFrame(fold_predictions)
        actual = predictions["actual"]
        predicted = predictions["predicted"]
        probabilities = predictions["probability"]

        results = {
            "fold": fold,
            "accuracy": accuracy_score(actual, predicted),
            "balanced_accuracy": balanced_accuracy_score(actual, predicted),
            "f1": f1_score(actual, predicted, zero_division=0),
            "roc_auc": roc_auc_score(actual, probabilities)
        }

        fold_results.append(results)
        all_predictions.extend(fold_predictions)

        print("\nFold metrics:")
        for metric, value in results.items():
            if metric != "fold":
                print(f"{metric}: {value:.4f}")

        print("Confusion matrix:")
        print(confusion_matrix(actual, predicted))

        torch.save(model.state_dict(), output_dir / f"model_fold_{fold}.pt")

        del model, optimizer, criterion

        if device.type == "cuda":
            torch.cuda.empty_cache()

    predictions_df = pd.DataFrame(all_predictions)
    results_df = pd.DataFrame(fold_results)

    predictions_df.to_csv(output_dir / "predictions.csv", index=False)
    results_df.to_csv(output_dir / "fold_metrics.csv", index=False)

    print("\n========== CROSS-VALIDATION SUMMARY ==========")
    print(results_df.to_string(index=False))
    print("\nMean metrics:")
    print(results_df.drop(columns="fold").mean().round(4).to_string())
    print("\nSaved results to:", output_dir)


if __name__ == "__main__":
    main()
