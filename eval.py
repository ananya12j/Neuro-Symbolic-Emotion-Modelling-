import torch
import numpy as np

from sklearn.metrics import (
accuracy_score,
f1_score,
classification_report,
confusion_matrix
)

import matplotlib.pyplot as plt
import seaborn as sns

from model import MultimodalTransformer

DEVICE = torch.device(
"cuda" if torch.cuda.is_available()
else "cpu"
)

model = MultimodalTransformer()

model.load_state_dict(
torch.load(
"best_model.pt",
map_location=DEVICE
)
)

model.to(DEVICE)

model.eval()

predictions = []
ground_truth = []

with torch.no_grad():


for batch in test_loader:

    outputs = model(
        batch["text"].to(DEVICE),
        batch["audio"].to(DEVICE),
        batch["visual"].to(DEVICE)
    )

    preds = torch.argmax(
        outputs,
        dim=1
    )

    predictions.extend(
        preds.cpu().numpy()
    )

    ground_truth.extend(
        batch["label"].numpy()
    )


accuracy = accuracy_score(
ground_truth,
predictions
)

f1 = f1_score(
ground_truth,
predictions,
average="weighted"
)

print(
f"Accuracy: {accuracy:.4f}"
)

print(
f"Weighted F1: {f1:.4f}"
)

print(
classification_report(
ground_truth,
predictions
)
)

cm = confusion_matrix(
ground_truth,
predictions
)

plt.figure(
figsize=(8,6)
)

sns.heatmap(
cm,
annot=True,
fmt="d",
cmap="Blues"
)

plt.title(
"CMU-MOSEI Confusion Matrix"
)

plt.xlabel(
"Predicted"
)

plt.ylabel(
"Actual"
)

plt.tight_layout()

plt.savefig(
"confusion_matrix.png",
dpi=300
)

plt.show()
