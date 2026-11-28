import numpy as np
import pandas as pd
import torch
from model_3dcnn_brnn import CNN3DBRNN

torch.manual_seed(42)
np.random.seed(42)
torch.set_num_threads(2)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

manifest = pd.read_csv(
    "Data_small_136/manifests/adni_progress_manifest.csv"
)

selected = []

for label in [0, 1]:
    selected.append(
        manifest[manifest["label"] == label]["subject_id"].drop_duplicates().iloc[:2]
    )

selected_ids = pd.concat(selected).tolist()
model = CNN3DBRNN().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = torch.nn.BCEWithLogitsLoss()

samples = []

for subject_id in selected_ids:
    rows = manifest[manifest["subject_id"] == subject_id].sort_values("sequence_index")
    volumes = [np.load(p).astype(np.float32) for p in rows["image_path"]]
    x = torch.from_numpy(np.stack(volumes)[None, :, None]).to(device)
    y = torch.tensor([float(rows["label"].iloc[0])], device=device)
    samples.append((subject_id, x, y))

print("Device:", device)
print("Subjects:", selected_ids)

for epoch in range(500):
    model.train()
    losses = []

    for _, x, y in samples:
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch + 1}/500 - Loss: {np.mean(losses):.4f}")

model.eval()

print("\nFinal predictions:")

with torch.no_grad():
    for subject_id, x, y in samples:
        probability = torch.sigmoid(model(x)).item()
        print(
            subject_id,
            "Actual:", int(y.item()),
            "Probability:", round(probability, 4)
        )

if device.type == "cuda":
    print("\nGPU memory:", round(torch.cuda.max_memory_allocated() / 1024**3, 2), "GB")
