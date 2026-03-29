#!/usr/bin/env python
# coding: utf-8

# In[ ]:

import wandb
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from collections import defaultdict
import numpy as np
from tqdm import tqdm
import random
import os
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve

EMB_PT = "../run/wavlm_large_embeddings.pt"
EXPERIMENT_NAME = EMB_PT.split("/")[-1].replace(".pt","")
PROJECT_NAME = "pretrained_model_extractors"

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# ===========================
#      CONFIG
# ===========================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
#EMB_PT = "../run/whisper_large_embeddings.pt"
BATCH_SIZE = 64
LR = 1e-4
EPOCHS = 30
THR_RANGE = np.linspace(0.1, 0.9, 17)   # search thresholds

# ===========================
#      Dataset
# ===========================
class EmbeddingDataset(Dataset):
    def __init__(self, embeddings, labels):
        self.embeddings = embeddings
        self.labels = labels

    def __len__(self):
        return self.embeddings.shape[0]

    def __getitem__(self, idx):
        return self.embeddings[idx], self.labels[idx]


# ===========================
#      MLP CLASSIFIER
# ===========================
class MLPClassifier(nn.Module):
    def __init__(self, in_dim, hidden_dim=256, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)  # logits
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


# ===========================
#      METRICS
# ===========================
def eval_segment_level(model, dataloader, threshold=0.5):
    model.eval()
    all_logits = []
    all_labels = []

    with torch.no_grad():
        for x, y in dataloader:
            x = x.to(DEVICE)
            y = y.to(DEVICE)

            logits = model(x)
            all_logits.append(logits.cpu())
            all_labels.append(y.cpu())

    all_logits = torch.cat(all_logits)
    all_labels = torch.cat(all_labels)

    probs = torch.sigmoid(all_logits).numpy()
    preds = (probs >= threshold).astype(int)
    y_true = all_labels.numpy().astype(int)

    acc = accuracy_score(y_true, preds)
    precision = precision_score(y_true, preds, average="binary", zero_division=0)
    recall = recall_score(y_true, preds, average="macro", zero_division=0)
    macro_f1 = f1_score(y_true, preds, average="macro", zero_division=0)

    try:
        auc = roc_auc_score(y_true, probs)
    except:
        auc = float("nan")

    return {
        "acc": acc,
        "precision": precision,
        "recall": recall,
        "macro_f1": macro_f1,
        "auc": auc,
        "logits": all_logits.numpy(),
        "labels": y_true,
    }

def eval_participant_level(meta, logits, labels, threshold):
    participant_probs = defaultdict(list)
    participant_labels = {}

    probs = torch.sigmoid(torch.tensor(logits)).numpy()

    for prob, label, pid in zip(probs, labels, meta["participant"]):
        participant_probs[pid].append(prob)
        participant_labels[pid] = int(label)

    pids = sorted(participant_probs.keys())

    final_preds = []
    final_labels = []
    final_probs = []

    for pid in pids:
        avg_prob = np.mean(participant_probs[pid])
        final_probs.append(avg_prob)
        final_labels.append(participant_labels[pid])
        final_preds.append(1 if avg_prob >= threshold else 0)

    acc = accuracy_score(final_labels, final_preds)
    precision = precision_score(final_labels, final_preds, average="binary", zero_division=0)
    recall = recall_score(final_labels, final_preds, average="macro", zero_division=0)
    macro_f1 = f1_score(final_labels, final_preds, average="macro", zero_division=0)

    try:
        auc = roc_auc_score(final_labels, final_probs)
    except:
        auc = float("nan")

    return {
        "acc": acc,
        "precision": precision,
        "recall": recall,
        "macro_f1": macro_f1,
        "auc": auc,
        "participant_probs": final_probs,
        "participant_labels": final_labels,
        "participant_ids": pids,
    }


def find_best_threshold(logits, labels):
    best_thr = 0.5
    best_macro_f1 = -1

    probs = torch.sigmoid(torch.tensor(logits)).numpy()
    labels = np.array(labels).astype(int)

    for thr in THR_RANGE:
        preds = (probs >= thr).astype(int)
        macro_f1 = f1_score(labels, preds, average="macro", zero_division=0)
        if macro_f1 > best_macro_f1:
            best_macro_f1 = macro_f1
            best_thr = thr

    return best_thr, best_macro_f1


# ===========================
#      TRAINING PIPELINE
# ===========================
def main():
    print("\n==== Loading Embeddings ====")
    data = torch.load(EMB_PT)
    embeddings = data["embeddings"]
    labels = data["labels"]
    labels = labels.float()
    meta = data["meta"]

    subsets = np.array(meta["subset"])

    # ==== 分 train / dev / test ====
    X_train = embeddings[subsets == "train"]
    y_train = labels[subsets == "train"]

    X_dev = embeddings[subsets == "dev"]
    y_dev = labels[subsets == "dev"]

    X_test = embeddings[subsets == "test"]
    y_test = labels[subsets == "test"]

    meta_dev = {k: np.array(v)[subsets == "dev"] for k, v in meta.items()}
    meta_test = {k: np.array(v)[subsets == "test"] for k, v in meta.items()}

    print(f"Train segments: {len(X_train)}")
    print(f"Dev segments:   {len(X_dev)}")
    print(f"Test segments:  {len(X_test)}")

    # ==== DataLoader ====
    train_loader = DataLoader(EmbeddingDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
    dev_loader = DataLoader(EmbeddingDataset(X_dev, y_dev), batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(EmbeddingDataset(X_test, y_test), batch_size=BATCH_SIZE, shuffle=False)

    # ==== Build Model ====
    in_dim = embeddings.shape[1]
    model = MLPClassifier(in_dim).to(DEVICE)

    # ==== Compute pos_weight ====
    y_train_np = y_train.numpy()
    num_pos = (y_train_np == 1).sum()
    num_neg = (y_train_np == 0).sum()
    pos_weight_val = num_neg / max(num_pos, 1)

    print(f"\npos_weight = {pos_weight_val:.3f}\n")

    pos_weight = torch.tensor([pos_weight_val], device=DEVICE)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    best_state = None
    best_dev_macro_f1 = -1
    best_dev_metrics = None

    #          TRAIN

    for epoch in range(1, EPOCHS + 1):
        model.train()
        losses = []

        for x, y in tqdm(train_loader, desc=f"Epoch {epoch}"):
            x = x.to(DEVICE)
            y = y.to(DEVICE)

            logits = model(x)
            loss = criterion(logits, y)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            losses.append(loss.item())

        avg_loss = np.mean(losses)

        # segment-level validation
        dev_metrics = eval_segment_level(model, dev_loader, threshold=0.5)

        print(f"[Epoch {epoch}] loss={avg_loss:.4f} | dev F1={dev_metrics['macro_f1']:.3f}, AUC={dev_metrics['auc']:.3f}")

        wandb.log({
        "epoch": epoch,
        "train_loss": avg_loss,
        "dev_macro_f1": dev_metrics["macro_f1"],
        "dev_auc": dev_metrics["auc"]
        })


        if dev_metrics["macro_f1"] > best_dev_macro_f1:
            best_dev_macro_f1 = dev_metrics["macro_f1"]
            best_state = model.state_dict()
            best_dev_metrics = dev_metrics

    print("\n==== Training Finished ====")
    print(f"Best Dev Segment-level Macro-F1 = {best_dev_macro_f1:.3f}")

    #  Load best model & find best threshold

    model.load_state_dict(best_state)

    print("\n==== Searching Best Threshold on Dev ====")
    best_thr, best_thr_macro_f1 = find_best_threshold(
        best_dev_metrics["logits"],
        best_dev_metrics["labels"]
    )
    print(f"Best Threshold = {best_thr:.3f} (dev F1={best_thr_macro_f1:.3f})")


    #    (Segment-level)

    print("\n==== Test Segment-level Metrics ====")
    test_seg = eval_segment_level(model, test_loader, threshold=best_thr)

    print(f"Segment: ACC={test_seg['acc']:.3f} | Precision={test_seg['precision']:.3f} | Macro-Recall={test_seg['recall']:.3f} | Macro-F1={test_seg['macro_f1']:.3f} | AUC={test_seg['auc']:.3f}")

    # (Participant-level)

    print("\n==== Test Participant-level Metrics ====")

    test_part = eval_participant_level(
        meta_test,
        test_seg["logits"],
        test_seg["labels"],
        threshold=best_thr
    )

    print(f"Participant: ACC={test_part['acc']:.3f} | Precision={test_part['precision']:.3f} |Recall={test_part['recall']:.3f} | Macro-F1={test_part['macro_f1']:.3f} | AUC={test_part['auc']:.3f}")

    wandb.log({
    "test_segment_acc": test_seg["acc"],
    "test_segment_precision": test_seg["precision"],
    "test_segment_recall": test_seg["recall"],
    "test_segment_macro_f1": test_seg["macro_f1"],
    "test_segment_auc": test_seg["auc"],

    "test_participant_acc": test_part["acc"],
    "test_participant_precision": test_part["precision"],
    "test_participant_recall": test_part["recall"],
    "test_participant_macro_f1": test_part["macro_f1"],
    "test_participant_auc": test_part["auc"],
})


    print("\n==== DONE ====")




    # Participant-level Confusion Matrix
    cm = confusion_matrix(
        test_part["participant_labels"],          # ← participant labels
        [1 if p >= best_thr else 0               # ← participant predictions
        for p in test_part["participant_probs"]]
        )

    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Control", "Depressed"],
            yticklabels=["Control", "Depressed"])
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix (Participant-level)")

    plt.savefig(f"confusion_matrix_{EXPERIMENT_NAME}.png")
    wandb.log({"confusion_matrix": wandb.Image(f"confusion_matrix_{EXPERIMENT_NAME}.png")})

    # Segment-level Confusion Matrix  ← NEW

    seg_probs = torch.sigmoid(torch.tensor(test_seg["logits"])).numpy()
    seg_preds = (seg_probs >= best_thr).astype(int)

    cm_seg = confusion_matrix(test_seg["labels"], seg_preds)

    plt.figure(figsize=(5, 4))
    sns.heatmap(cm_seg, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Control", "Depressed"],
            yticklabels=["Control", "Depressed"])
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix (Segment-level)")
    plt.savefig(f"confusion_matrix_seg_{EXPERIMENT_NAME}.png")
    wandb.log({"confusion_matrix_segment": wandb.Image(f"confusion_matrix_seg_{EXPERIMENT_NAME}.png")})
    plt.close()

    # ROC Curve

    probs = torch.sigmoid(torch.tensor(test_seg["logits"])).numpy()
    fpr, tpr, _ = roc_curve(
    test_part["participant_labels"],
    test_part["participant_probs"]
    )
    plt.figure()
    plt.plot(fpr, tpr, label="ROC Curve")
    plt.plot([0,1],[0,1],'--')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()

    plt.savefig(f"roc_curve_{EXPERIMENT_NAME}.png")
    wandb.log({"roc_curve": wandb.Image("roc_curve_{EXPERIMENT_NAME}.png")})


if __name__ == "__main__":
    set_seed(42)
    wandb.init(
    project=PROJECT_NAME,
    name=EXPERIMENT_NAME,
    config={
        "embedding_file": EMB_PT,
        "batch_size": BATCH_SIZE,
        "lr": LR,
        "epochs": EPOCHS,
        "model": "MLP",
    }
)
    main()

