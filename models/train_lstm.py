"""
LSTM Threat Classifier
Input:  sequence of (x, y, altitude, speed, heading, dist_to_zone, approach_rate)
Output: threat class probabilities — hostile / friendly / bird / unknown

Architecture:
  Bidirectional LSTM → Attention → Dense → Softmax
"""

import sys
sys.path.insert(0, '/home/claude/drone_detection')

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import json
import warnings
warnings.filterwarnings('ignore')

DEVICE     = 'cpu'
SEQ_LEN    = 30          # frames per sequence window
FEATURES   = ['x', 'y', 'altitude', 'speed', 'heading',
               'dist_to_zone', 'approach_rate']
BATCH_SIZE = 64
EPOCHS     = 25
LR         = 1e-3

# ── Dataset ────────────────────────────────────────────────
class DroneTrackDataset(Dataset):
    def __init__(self, sequences, labels):
        self.X = torch.FloatTensor(sequences)
        self.y = torch.LongTensor(labels)

    def __len__(self): return len(self.X)
    def __getitem__(self, i): return self.X[i], self.y[i]

def build_sequences(df, scaler=None, fit_scaler=False):
    """Slide a window of SEQ_LEN over each track to create sequences."""
    seqs, labs = [], []
    for tid, group in df.groupby('track_id'):
        group = group.sort_values('frame')
        vals  = group[FEATURES].values
        label = group['label'].iloc[0]
        if fit_scaler:
            pass  # fit after collecting all
        for start in range(0, len(vals) - SEQ_LEN + 1, SEQ_LEN // 2):
            seqs.append(vals[start:start + SEQ_LEN])
            labs.append(label)
    return np.array(seqs), np.array(labs)

# ── Model ──────────────────────────────────────────────────
class AttentionLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=2, num_classes=4, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers,
            batch_first=True, bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0)
        self.attention = nn.Linear(hidden_size * 2, 1)
        self.dropout   = nn.Dropout(dropout)
        self.fc1       = nn.Linear(hidden_size * 2, 64)
        self.fc2       = nn.Linear(64, num_classes)
        self.relu      = nn.ReLU()

    def forward(self, x):
        out, _ = self.lstm(x)               # (B, T, 2H)
        attn_w = torch.softmax(self.attention(out), dim=1)  # (B, T, 1)
        context = (out * attn_w).sum(dim=1) # (B, 2H)
        out = self.dropout(self.relu(self.fc1(context)))
        return self.fc2(out)

# ── Training ───────────────────────────────────────────────
def train():
    print("=" * 55)
    print("LSTM THREAT CLASSIFIER — TRAINING")
    print("=" * 55)

    df = pd.read_parquet('/home/claude/drone_detection/data/tracks.parquet')

    # Split tracks (not frames) to prevent data leakage
    track_ids = df['track_id'].unique()
    labels_by_id = df.groupby('track_id')['label'].first()
    train_ids, test_ids = train_test_split(
        track_ids, test_size=0.2, random_state=42,
        stratify=labels_by_id.loc[track_ids])

    train_df = df[df['track_id'].isin(train_ids)]
    test_df  = df[df['track_id'].isin(test_ids)]

    X_train, y_train_str = build_sequences(train_df)
    X_test,  y_test_str  = build_sequences(test_df)

    # Scale features
    n, t, f = X_train.shape
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train.reshape(-1, f)).reshape(n, t, f)
    n2 = X_test.shape[0]
    X_test  = scaler.transform(X_test.reshape(-1, f)).reshape(n2, t, f)

    # Encode labels
    le = LabelEncoder()
    y_train = le.fit_transform(y_train_str)
    y_test  = le.transform(y_test_str)

    print(f"\nClasses: {list(le.classes_)}")
    print(f"Train sequences: {len(X_train)} | Test: {len(X_test)}")

    train_ds = DroneTrackDataset(X_train, y_train)
    test_ds  = DroneTrackDataset(X_test,  y_test)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE)

    model = AttentionLSTM(
        input_size=len(FEATURES), hidden_size=128,
        num_layers=2, num_classes=len(le.classes_)).to(DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS)
    criterion = nn.CrossEntropyLoss()

    best_acc  = 0
    history   = []

    for epoch in range(1, EPOCHS + 1):
        # Train
        model.train()
        total_loss, correct, total = 0, 0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
            correct    += (out.argmax(1) == yb).sum().item()
            total      += len(yb)
        train_acc = correct / total
        scheduler.step()

        # Eval
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for xb, yb in test_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                out = model(xb)
                correct += (out.argmax(1) == yb).sum().item()
                total   += len(yb)
        val_acc = correct / total
        history.append({'epoch': epoch, 'loss': round(total_loss/len(train_loader), 4),
                        'train_acc': round(train_acc, 4), 'val_acc': round(val_acc, 4)})

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), '/home/claude/drone_detection/models/lstm_best.pt')

        if epoch % 5 == 0 or epoch == 1:
            print(f"  Epoch {epoch:02d}/{EPOCHS} | Loss: {total_loss/len(train_loader):.4f} "
                  f"| Train acc: {train_acc:.3f} | Val acc: {val_acc:.3f}")

    print(f"\nBest val accuracy: {best_acc:.3f}")

    # Final evaluation
    model.load_state_dict(torch.load('/home/claude/drone_detection/models/lstm_best.pt'))
    model.eval()
    all_preds, all_true = [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            out = model(xb.to(DEVICE))
            all_preds.extend(out.argmax(1).cpu().numpy())
            all_true.extend(yb.numpy())

    print("\n--- Classification Report ---")
    print(classification_report(all_true, all_preds, target_names=le.classes_))

    # Save artifacts
    joblib.dump(scaler, '/home/claude/drone_detection/models/scaler.pkl')
    joblib.dump(le,     '/home/claude/drone_detection/models/label_encoder.pkl')
    with open('/home/claude/drone_detection/models/history.json', 'w') as f:
        json.dump(history, f)
    with open('/home/claude/drone_detection/models/config.json', 'w') as f:
        json.dump({'seq_len': SEQ_LEN, 'features': FEATURES,
                   'classes': list(le.classes_), 'best_val_acc': best_acc}, f)
    print("\nAll model artifacts saved.")
    print("=" * 55)

if __name__ == '__main__':
    train()
