#!/usr/bin/env python
# coding: utf-8

# In[ ]:


#!/usr/bin/env python3
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, recall_score, confusion_matrix
from collections import defaultdict
from tqdm import tqdm
import wandb
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve,precision_score
# ======================
#      CONFIG
# ======================
PROJECT_NAME = "pretrained_model_extractors"
EXPERIMENT_NAME = "roberta_depression_mlp"

EMB_PT = "../run/text_segment_embeddings.pt"
META_CSV = "../run/meta_info_clean.csv"   # <-- 使用 target 列
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BATCH = 64
LR = 1e-4
EPOCHS = 30
THR_RANGE = np.linspace(0.1, 0.9, 17)

# ======================
# Dataset
# ======================
class SegDataset(Dataset):
    def __init__(self, x, y):
        self.x = x
        self.y = y
    def __len__(self):
        return self.x.shape[0]
    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]

# ======================
# MLP classifier
# ======================
class MLP(nn.Module):
    def __init__(self, in_dim, hidden=256, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1)
        )
    def forward(self, x):
        return self.net(x).squeeze(-1)

# ======================
# Metrics
# ======================
def eval_segment(model, loader, thr=0.5):
    model.eval()
    logits_all, labels_all = [], []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE)
            y = y.to(DEVICE)
            logits = model(x)
            logits_all.append(logits.cpu())
            labels_all.append(y.cpu())

    logits_all = torch.cat(logits_all)
    labels_all = torch.cat(labels_all)

    probs = torch.sigmoid(logits_all).numpy()
    preds = (probs >= thr).astype(int)

    y_true = labels_all.numpy()

    try:
        auc = roc_auc_score(y_true, probs)
    except:
        auc = float("nan")

    return {
        "acc": accuracy_score(y_true, preds),
        "precision": precision_score(y_true, preds, zero_division=0),
        "recall": recall_score(y_true, preds, average="macro", zero_division=0),
        "macro_f1": f1_score(y_true, preds, average="macro", zero_division=0),
        "auc": auc,
        "logits": logits_all.numpy(),
        "labels": y_true
    }

def eval_participant(meta, logits, labels, thr):
    probs = torch.sigmoid(torch.tensor(logits)).numpy()

    part_probs = defaultdict(list)
    part_label = {}

    for p, prob, label in zip(meta["participant"], probs, labels):
        part_probs[p].append(prob)
        part_label[p] = label

    final_preds, final_labels, final_probs = [], [], []

    for p in sorted(part_probs.keys()):
        avg_prob = np.mean(part_probs[p])
        final_probs.append(avg_prob)
        final_preds.append(1 if avg_prob >= thr else 0)
        final_labels.append(part_label[p])

    try:
        auc = roc_auc_score(final_labels, final_probs)
    except:
        auc = float("nan")

    return {
    "acc": accuracy_score(final_labels, final_preds),
    "precision": precision_score(final_labels, final_preds, zero_division=0),
    "recall": recall_score(final_labels, final_preds, average="macro", zero_division=0),
    "macro_f1": f1_score(final_labels, final_preds, average="macro", zero_division=0),
    "auc": auc
    }


def participant_confusion_and_errors(meta, logits, labels, thr):
    """
    meta: dict with key 'participant'
    logits: segment-level logits (numpy or list)
    labels: segment-level true labels
    thr: decision threshold
    """
    probs = torch.sigmoid(torch.tensor(logits)).numpy()

    part_probs = defaultdict(list)
    part_label = {}

    for p, prob, label in zip(meta["participant"], probs, labels):
        part_probs[p].append(prob)
        part_label[p] = label  # same for all segments of a participant

    participants = []
    y_true = []
    y_pred = []
    y_prob = []

    for p in sorted(part_probs.keys()):
        avg_prob = np.mean(part_probs[p])
        pred = 1 if avg_prob >= thr else 0

        participants.append(p)
        y_true.append(part_label[p])
        y_pred.append(pred)
        y_prob.append(avg_prob)

    # confusion matrix
    cm = confusion_matrix(y_true, y_pred)

    # misclassified participants
    false_pos = [p for p, yt, yp in zip(participants, y_true, y_pred) if yt == 0 and yp == 1]
    false_neg = [p for p, yt, yp in zip(participants, y_true, y_pred) if yt == 1 and yp == 0]

    return {
        "cm": cm,
        "participants": participants,
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "false_positive": false_pos,
        "false_negative": false_neg,
    }


def find_best_threshold(logits, labels):
    probs = torch.sigmoid(torch.tensor(logits)).numpy()
    labels = np.array(labels).astype(int)

    best_macro_f1 = -1
    best_thr = 0.5

    for thr in THR_RANGE:
        preds = (probs >= thr).astype(int)
        macro_f1 = f1_score(labels, preds, average="macro", zero_division=0)

        if macro_f1 > best_macro_f1:
            best_macro_f1 = macro_f1
            best_thr = thr

    return best_thr, best_macro_f1


# ======================
# Main Training
# ======================
def main():
    print("==== Loading text segment embeddings ====")
    data = torch.load(EMB_PT)

    X = data["embeddings"]         # (N_segments, hidden)
    participants = np.array(data["participant"])

    print("==== Loading meta info (true targets) ====")
    meta_df = pd.read_csv(META_CSV)

    # map: pid → target, subset
    target_dict = {str(pid): t for pid, t in zip(meta_df.participant, meta_df.target)}
    subset_dict = {str(pid): s for pid, s in zip(meta_df.participant, meta_df.subset)}

    # labels of each segment
    labels = np.array([target_dict[str(pid)] for pid in participants], dtype=np.float32)
    subsets = np.array([subset_dict[str(pid)] for pid in participants])

    # split
    X_train = X[subsets == "train"]
    y_train = labels[subsets == "train"]

    X_dev = X[subsets == "dev"]
    y_dev = labels[subsets == "dev"]

    X_test = X[subsets == "test"]
    y_test = labels[subsets == "test"]

    meta_dev = {"participant": participants[subsets == "dev"]}
    meta_test = {"participant": participants[subsets == "test"]}

    print(f"Train segments: {len(X_train)}")
    print(f"Dev segments:   {len(X_dev)}")
    print(f"Test segments:  {len(X_test)}")

    train_loader = DataLoader(SegDataset(X_train, y_train), batch_size=BATCH, shuffle=True)
    dev_loader = DataLoader(SegDataset(X_dev, y_dev), batch_size=BATCH)
    test_loader = DataLoader(SegDataset(X_test, y_test), batch_size=BATCH)

    in_dim = X.shape[1]
    model = MLP(in_dim).to(DEVICE)

    # pos_weight
    num_pos = (y_train == 1).sum()
    num_neg = (y_train == 0).sum()
    pos_weight = torch.tensor([num_neg / num_pos], device=DEVICE)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    best_state = None
    best_f1 = -1
    best_dev_metrics = None

    # ========= TRAIN LOOP =========
    for ep in range(1, EPOCHS + 1):
        model.train()
        losses = []

        for x, y in train_loader:
            x = x.to(DEVICE)
            y = y.to(DEVICE)
            logits = model(x)
            loss = criterion(logits, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        dev_metrics = eval_segment(model, dev_loader)
        print(f"Epoch {ep} | Loss={np.mean(losses):.4f} | Dev Macro-F1={dev_metrics['macro_f1']:.3f}")

        wandb.log({
        "epoch": ep,
        "train_loss": np.mean(losses),
        "dev_macro_f1": dev_metrics["macro_f1"],
        "dev_auc": dev_metrics["auc"]
        })

        if dev_metrics["macro_f1"] > best_f1:
            best_f1 = dev_metrics["macro_f1"]
            best_state = model.state_dict()
            best_dev_metrics = dev_metrics

    print("\n==== Training Finished ====")
    print(f"Best Dev F1 = {best_f1:.3f}")

    # ========= BEST THRESHOLD =========
    best_thr, best_thr_macro_f1 = find_best_threshold(
    best_dev_metrics["logits"],
    best_dev_metrics["labels"]
    )

    print(f"Best Threshold = {best_thr:.3f} (dev Macro-F1={best_thr_macro_f1:.3f})")
    model.load_state_dict(best_state)

    # ========= TEST: Segment =========
    print("\n==== Test (Segment-level) ====")
    test_seg = eval_segment(model, test_loader, best_thr)
    print(f"Segment: ACC={test_seg['acc']:.3f} | Precision={test_seg['precision']:.3f} | Macro-Recall={test_seg['recall']:.3f} | Macro-F1={test_seg['macro_f1']:.3f} | AUC={test_seg['auc']:.3f}")

    # ========= TEST: Participant =========
    print("\n==== Test (Participant-level) ====")
    test_part = eval_participant(meta_test, test_seg["logits"], test_seg["labels"], best_thr)
    print(f"Participant: ACC={test_part['acc']:.3f} | Precision={test_part['precision']:.3f} |Macro-Recall={test_part['recall']:.3f} | Macro-F1={test_part['macro_f1']:.3f} | AUC={test_part['auc']:.3f}")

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
    "test_participant_auc": test_part["auc"]
    })


    # ========= CONFUSION MATRIX & ERROR ANALYSIS =========
    print("\n==== Participant-level Confusion Matrix & Errors ====")

    analysis = participant_confusion_and_errors(
        meta_test,
        test_seg["logits"],
        test_seg["labels"],
        best_thr
    )

    # ===== Participant-level Confusion Matrix =====
    cm_part = confusion_matrix(analysis["y_true"], analysis["y_pred"])

    plt.figure(figsize=(5, 4))
    sns.heatmap(cm_part, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Control", "Depressed"],
                yticklabels=["Control", "Depressed"])
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix (Participant-level)")
    plt.savefig(f"confusion_matrix_part_{EXPERIMENT_NAME}.png")
    wandb.log({"confusion_matrix_participant": wandb.Image(f"confusion_matrix_part_{EXPERIMENT_NAME}.png")})
    plt.close()

    # ===== Segment-level Confusion Matrix ← NEW =====
    seg_probs = torch.sigmoid(torch.tensor(test_seg["logits"])).numpy()
    seg_preds = (seg_probs >= best_thr).astype(int)
    seg_labels = np.array(test_seg["labels"]).astype(int)
    cm_seg = confusion_matrix(test_seg["labels"].astype(int), seg_preds)

    print("\n==== Test (Segment-level) Confusion Matrix ====")
    print(cm_seg)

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

    # ===== ROC Curve =====
    probs = torch.sigmoid(torch.tensor(test_seg["logits"])).numpy()
    fpr, tpr, _ = roc_curve(test_seg["labels"], probs)

    plt.figure()
    plt.plot(fpr, tpr, label="ROC Curve")
    plt.plot([0, 1], [0, 1], '--')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.savefig(f"roc_curve_{EXPERIMENT_NAME}.png")
    wandb.log({"roc_curve": wandb.Image(f"roc_curve_{EXPERIMENT_NAME}.png")})
    plt.close()

    # ===== Error Analysis =====
    cm = analysis["cm"]
    tn, fp, fn, tp = cm.ravel()

    print("Confusion Matrix:")
    print(cm)
    print(f"TN={tn}, FP={fp}, FN={fn}, TP={tp}")

    print("\nFalse Positives (Non-depressed → Predicted depressed):")
    print(analysis["false_positive"])

    print("\nFalse Negatives (Depressed → Predicted non-depressed):")
    print(analysis["false_negative"])

    # ========= SAVE MISCLASSIFIED PARTICIPANTS =========
    pd.DataFrame({
        "participant": analysis["false_positive"],
        "true_label": 0,
        "predicted_label": 1
    }).to_csv("participant_false_positive.csv", index=False)

    pd.DataFrame({
        "participant": analysis["false_negative"],
        "true_label": 1,
        "predicted_label": 0
    }).to_csv("participant_false_negative.csv", index=False)

    print("Saved misclassified participant lists to CSV.")


    print("\n==== DONE ====")


if __name__ == "__main__":

    wandb.init(
        project=PROJECT_NAME,
        name=EXPERIMENT_NAME,
        config={
        "embedding_file": EMB_PT,
        "batch_size": BATCH,
        "lr": LR,
        "epochs": EPOCHS,
        "model": "MLP"
        }
    )
    main()


