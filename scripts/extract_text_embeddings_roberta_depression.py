#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import os
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm

# 输入与输出路径
TEXT_DIR = "../participant_transcripts"          # 你的 txt 输出目录
OUT_PATH = "roberta_depression_embeddings.pt"    # 保存 embedding 的结果

MODEL_NAME = "rafalposwiata/roberta-large-depression"

MAX_TOKENS = 512       # Roberta 最大支持 514，你可以用 512
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_model():
    print(f"== Loading Model: {MODEL_NAME} ==")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME)
    model = model.to(DEVICE)
    model.eval()
    return tokenizer, model


def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output[0]  # last hidden states
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask_expanded, dim=1) / torch.clamp(
        input_mask_expanded.sum(dim=1), min=1e-9
    )


def main():
    tokenizer, model = load_model()

    text_dir = Path(TEXT_DIR)
    txt_files = sorted(text_dir.glob("*.txt"))

    print(f"Found {len(txt_files)} transcript files.")

    embeddings = {}  # {pid : 1024-d vector}

    for txt_path in tqdm(txt_files, desc="Extracting embeddings"):
        pid = txt_path.stem  # "300.txt" -> "300"

        with open(txt_path, "r", encoding="utf-8") as f:
            text = f.read().strip()

        if len(text) == 0:
            print(f"[WARN] Empty transcript: {txt_path}")
            continue

        # Roberta tokenizer
        inputs = tokenizer(
            text,
            truncation=True,
            max_length=MAX_TOKENS,
            padding="max_length",
            return_tensors="pt"
        ).to(DEVICE)

        with torch.no_grad():
            outputs = model(**inputs)

        # Mean pooling
        emb = mean_pooling(outputs, inputs["attention_mask"])
        emb = emb.squeeze().cpu()  # shape: (hidden_dim)

        embeddings[pid] = emb

    # 保存为 pt 文件
    torch.save(embeddings, OUT_PATH)

    print(f"\nSaved text embeddings → {OUT_PATH}")
    print(f"Total participants encoded: {len(embeddings)}")
    print("Done.")


if __name__ == "__main__":
    main()

