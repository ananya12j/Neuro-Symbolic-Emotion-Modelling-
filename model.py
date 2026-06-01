import torch
import torch.nn as nn
import torch.nn.functional as F


class TextEncoder(nn.Module):

    def __init__(
        self,
        input_dim=300,
        hidden_dim=128
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            batch_first=True,
            bidirectional=True
        )

    def forward(self, x):

        output, (hidden, cell) = self.lstm(x)

        hidden = torch.cat(
            (
                hidden[-2],
                hidden[-1]
            ),
            dim=-1
        )

        return hidden


class AudioEncoder(nn.Module):

    def __init__(
        self,
        input_dim=74,
        hidden_dim=256
    ):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim)
        )

    def forward(self, x):

        return self.network(x)


class VisualEncoder(nn.Module):

    def __init__(
        self,
        input_dim=35,
        hidden_dim=256
    ):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim)
        )

    def forward(self, x):

        return self.network(x)


class MultimodalTransformer(nn.Module):

    def __init__(
        self,
        hidden_dim=256,
        num_heads=8,
        num_layers=3
    ):

        super().__init__()

        self.text_encoder = TextEncoder()

        self.audio_encoder = AudioEncoder()

        self.visual_encoder = VisualEncoder()

        self.text_projection = nn.Linear(
            256,
            hidden_dim
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            batch_first=True,
            dropout=0.2
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        self.fusion_layer = nn.Sequential(
            nn.Linear(hidden_dim * 3, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256)
        )

        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 3)
        )

    def forward(
        self,
        text,
        audio,
        visual
    ):

        text_features = self.text_encoder(text)

        audio_features = self.audio_encoder(audio)

        visual_features = self.visual_encoder(visual)

        text_features = self.text_projection(
            text_features
        )

        multimodal_sequence = torch.stack(
            [
                text_features,
                audio_features,
                visual_features
            ],
            dim=1
        )

        transformer_output = self.transformer(
            multimodal_sequence
        )

        fused_features = transformer_output.reshape(
            transformer_output.size(0),
            -1
        )

        fused_features = self.fusion_layer(
            fused_features
        )

        logits = self.classifier(
            fused_features
        )

        return logits


class SymbolicReasoner:

    def __init__(
        self,
        confidence_threshold=0.60
    ):
        self.confidence_threshold = confidence_threshold

    def detect_conflict(
        self,
        text_probs,
        audio_probs,
        visual_probs
    ):

        text_pred = torch.argmax(
            text_probs
        ).item()

        audio_pred = torch.argmax(
            audio_probs
        ).item()

        visual_pred = torch.argmax(
            visual_probs
        ).item()

        confidence = max(
            text_probs.max().item(),
            audio_probs.max().item(),
            visual_probs.max().item()
        )

        disagreement = len(
            {
                text_pred,
                audio_pred,
                visual_pred
            }
        ) > 1

        if (
            disagreement and
            confidence <
            self.confidence_threshold
        ):
            return "AMBIGUOUS"

        return "CONSISTENT"


class NeuroSymbolicFramework:

    def __init__(self):

        self.reasoner = SymbolicReasoner()

    def resolve_prediction(
        self,
        text_probs,
        audio_probs,
        visual_probs,
        fused_probs
    ):

        status = self.reasoner.detect_conflict(
            text_probs,
            audio_probs,
            visual_probs
        )

        if status == "AMBIGUOUS":

            confidence = fused_probs.max()

            adjusted_probs = (
                fused_probs * 0.85
            )

            return adjusted_probs

        return fused_probs


if __name__ == "__main__":

    batch_size = 16

    text = torch.randn(
        batch_size,
        50,
        300
    )

    audio = torch.randn(
        batch_size,
        74
    )

    visual = torch.randn(
        batch_size,
        35
    )

    model = MultimodalTransformer()

    outputs = model(
        text,
        audio,
        visual
    )

    print(
        "Output Shape:",
        outputs.shape
    )