import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader

from model import MultimodalTransformer
from dataset import CMUMOSEIDataset

DEVICE = torch.device(
"cuda" if torch.cuda.is_available()
else "cpu"
)

NUM_EPOCHS = 50
LEARNING_RATE = 1e-4
BATCH_SIZE = 32

model = MultimodalTransformer().to(
DEVICE
)

criterion = nn.CrossEntropyLoss()

optimizer = Adam(
model.parameters(),
lr=LEARNING_RATE
)

train_loader = DataLoader(
train_dataset,
batch_size=BATCH_SIZE,
shuffle=True
)

val_loader = DataLoader(
val_dataset,
batch_size=BATCH_SIZE,
shuffle=False
)

best_val_loss = float("inf")

for epoch in range(NUM_EPOCHS):


model.train()

running_loss = 0

for batch in train_loader:

    text = batch["text"].to(
        DEVICE
    )

    audio = batch["audio"].to(
        DEVICE
    )

    visual = batch["visual"].to(
        DEVICE
    )

    labels = batch["label"].to(
        DEVICE
    )

    optimizer.zero_grad()

    outputs = model(
        text,
        audio,
        visual
    )

    loss = criterion(
        outputs,
        labels
    )

    loss.backward()

    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0
    )

    optimizer.step()

    running_loss += loss.item()

train_loss = (
    running_loss /
    len(train_loader)
)

model.eval()

val_loss = 0

with torch.no_grad():

    for batch in val_loader:

        outputs = model(
            batch["text"].to(DEVICE),
            batch["audio"].to(DEVICE),
            batch["visual"].to(DEVICE)
        )

        loss = criterion(
            outputs,
            batch["label"].to(DEVICE)
        )

        val_loss += loss.item()

val_loss = val_loss / len(
    val_loader
)

print(
    f"Epoch {epoch+1} | "
    f"Train Loss: {train_loss:.4f} | "
    f"Val Loss: {val_loss:.4f}"
)

if val_loss < best_val_loss:

    best_val_loss = val_loss

    torch.save(
        model.state_dict(),
        "best_model.pt"
    )

