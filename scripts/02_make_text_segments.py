#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import os
from pathlib import Path
from transformers import AutoTokenizer
import json

TEXT_DIR = "../participant_transcripts"
OUT_JSON = "../run/text_segments.json"

MODEL_NAME = "rafalposwiata/roberta-large-depression"
MAX_TOK = 512
STRIDE = 384  # 512 - 128 overlap = 25% overlap

def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    text_dir = Path(TEXT_DIR)

    segments = []  # list of dicts

    for txt in sorted(text_dir.glob("*.txt")):
        pid = txt.stem.strip()
        text = txt.read_text().strip()

        if not text:
            print(f"[WARN] Empty transcript: {pid}")
            continue

        tokens = tokenizer.encode(text, add_special_tokens=True)
        n = len(tokens)

        seg_id = 0
        for i in range(0, n, STRIDE):
            chunk = tokens[i:i+MAX_TOK]
            segments.append({
                "participant": pid,
                "segment_id": seg_id,
                "tokens": chunk
            })
            seg_id += 1

    # save
    with open(OUT_JSON, "w") as f:
        json.dump(segments, f)

    print(f"Saved text segments → {OUT_JSON}")
    print(f"Total segments: {len(segments)}")

if __name__ == "__main__":
    main()

