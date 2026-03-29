#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import json
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel

JSON_PATH = "../run/text_segments.json"
OUT_PT = "../run/text_segment_embeddings.pt"

MODEL_NAME = "rafalposwiata/roberta-large-depression"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output[0]  # last hidden layer
    mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return (token_embeddings * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1e-9)


def main():
    print("== Loading model ==")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(DEVICE)
    model.eval()

    print("\n== Loading JSON segments ==")
    with open(JSON_PATH, "r") as f:
        segments = json.load(f)

    all_embeddings = []
    all_participants = []
    all_seg_ids = []

    print("\n== Extracting embeddings ==")
    for seg in tqdm(segments):
        pid = seg["participant"]
        seg_id = seg["segment_id"]
        token_ids = seg["tokens"]

        # ===============================
        # 1. If segment is empty or too short
        # ===============================
        if len(token_ids) < 2:
            # create minimal fake input: [CLS][SEP]
            token_ids = [tokenizer.cls_token_id, tokenizer.sep_token_id]

        # convert tokens to tensors
        input_ids = torch.tensor([token_ids], dtype=torch.long).to(DEVICE)
        attention_mask = torch.ones_like(input_ids).to(DEVICE)

        # ===============================
        # 2. Run model safely
        # ===============================
        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)

        # ===============================
        # 3. Mean pooling
        # ===============================
        emb = mean_pooling(outputs, attention_mask)    # (1, hidden)
        emb = emb.squeeze().cpu()

        all_embeddings.append(emb)
        all_participants.append(pid)
        all_seg_ids.append(seg_id)

    # ===============================
    # Save all segment embeddings
    # ===============================
    print("\n== Saving embeddings ==")

    all_embeddings = torch.stack(all_embeddings)

    torch.save({
        "embeddings": all_embeddings,
        "participant": all_participants,
        "segment_id": all_seg_ids,
    }, OUT_PT)

    print(f"Saved → {OUT_PT}")
    print("Embedding shape:", all_embeddings.shape)


if __name__ == "__main__":
    main()

