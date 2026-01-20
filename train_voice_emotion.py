import os
import librosa
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

# ---- CONFIG ----
EMOTIONS = ['angry', 'fear', 'happy', 'neutral', 'sad']
EMOTION_TO_IDX = {e: i for i, e in enumerate(EMOTIONS)}

SAMPLE_RATE = 16000
AUDIO_DURATION = 3.0  # seconds
TARGET_SAMPLES = int(SAMPLE_RATE * AUDIO_DURATION)

N_MELS = 64

DATA_DIR = r"C:\Users\USER\anaconda3\Lib\site-packages\DKproject\multimodal_emotion_detection\dataset"
BATCH_SIZE = 16
EPOCHS = 20
LR = 1e-3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---- DATASET ----
class VoiceEmotionDataset(Dataset):
    def __init__(self, file_paths, labels):
        self.file_paths = file_paths
        self.labels = labels

    def __len__(self):
        return len(self.file_paths)

    def _load_audio(self, path):
        y, sr = librosa.load(path, sr=SAMPLE_RATE, mono=True)
        # Pad or crop to fixed length
        if len(y) < TARGET_SAMPLES:
            pad_len = TARGET_SAMPLES - len(y)
            y = np.pad(y, (0, pad_len), mode='constant')
        elif len(y) > TARGET_SAMPLES:
            y = y[:TARGET_SAMPLES]
        return y

    def _extract_features(self, y):
        # Mel spectrogram
        mel_spec = librosa.feature.melspectrogram(
            y=y,
            sr=SAMPLE_RATE,
            n_fft=1024,
            hop_length=256,
            n_mels=N_MELS
        )
        log_mel = librosa.power_to_db(mel_spec + 1e-9)
        # Normalize
        mean = np.mean(log_mel)
        std = np.std(log_mel) + 1e-9
        log_mel = (log_mel - mean) / std
        return log_mel.astype(np.float32)

    def __getitem__(self, idx):
        path = self.file_paths[idx]
        label = self.labels[idx]
        y = self._load_audio(path)
        feat = self._extract_features(y)  # (n_mels, time)
        feat = np.expand_dims(feat, axis=0)  # (1, n_mels, time)
        return torch.tensor(feat), torch.tensor(label, dtype=torch.long)


def load_files_and_labels(root_dir):
    file_paths = []
    labels = []
    for emotion in EMOTIONS:
        emotion_dir = os.path.join(root_dir, emotion)
        if not os.path.isdir(emotion_dir):
            print(f"⚠️ Missing folder for emotion: {emotion}")
            continue
        for fname in os.listdir(emotion_dir):
            if fname.lower().endswith((".wav", ".flac", ".mp3", ".ogg")):
                file_paths.append(os.path.join(emotion_dir, fname))
                labels.append(EMOTION_TO_IDX[emotion])
    return file_paths, labels


# ---- MODEL ----
class CNNEmotionModel(nn.Module):
    def __init__(self, n_mels=N_MELS, n_classes=len(EMOTIONS)):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d((2, 2)),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d((2, 2)),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, n_classes)
        )

    def forward(self, x):
        x = self.features(x)   # (B, 64, 1, 1)
        x = self.classifier(x) # (B, n_classes)
        return x


# ---- TRAIN / VAL LOOP ----
def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for x, y in loader:
        x = x.to(DEVICE)
        y = y.to(DEVICE)

        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * x.size(0)
        preds = torch.argmax(logits, dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)

    return running_loss / total, correct / total


def eval_epoch(model, loader, criterion):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE)
            y = y.to(DEVICE)
            logits = model(x)
            loss = criterion(logits, y)

            running_loss += loss.item() * x.size(0)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)

    return running_loss / total, correct / total


def main():
    # Load all files and labels
    files, labels = load_files_and_labels(DATA_DIR)
    print(f"Total audio files: {len(files)}")

    if len(files) == 0:
        print("❌ No audio files found. Check DATA_DIR and file extensions.")
        return

    # Train/val split (80/20)
    train_files, val_files, train_labels, val_labels = train_test_split(
        files,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels
    )

    print(f"Train: {len(train_files)} | Val: {len(val_files)}")

    train_ds = VoiceEmotionDataset(train_files, train_labels)
    val_ds = VoiceEmotionDataset(val_files, val_labels)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    model = CNNEmotionModel().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    best_val_acc = 0.0

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion)
        val_loss, val_acc = eval_epoch(model, val_loader, criterion)

        print(f"Epoch {epoch:02d} | "
              f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.3f} | "
              f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.3f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "model_state": model.state_dict(),
                "emotion_to_idx": EMOTION_TO_IDX,
                "emotions": EMOTIONS,
                "n_mels": N_MELS,
                "sample_rate": SAMPLE_RATE,
                "target_samples": TARGET_SAMPLES
            }, os.path.join(os.path.dirname(__file__), "voice_emotion_cnn.pth"))
            print(f"✅ Saved best model (val_acc={best_val_acc:.3f})")

    print("Training finished. Best val acc:", best_val_acc)


if __name__ == "__main__":
    main()
