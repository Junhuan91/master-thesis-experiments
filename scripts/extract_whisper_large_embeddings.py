#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import os
import pandas as pd
import torch
import torchaudio
from tqdm import tqdm
from transformers import WhisperProcessor, WhisperModel

SEGMENT_CSV = "../run/segments_index.csv"
AUDIO_DIR = "../run/participant_wavs"
OUT_EMB_PT = "../run/whisper_large_embeddings.pt"

MODEL_NAME = "openai/whisper-large-v3"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("== Loading Whisper-Large-v3 Encoder ==")
processor = WhisperProcessor.from_pretrained(MODEL_NAME)
model = WhisperModel.from_pretrained(MODEL_NAME).to(DEVICE)
model.eval()

sr_target = processor.feature_extractor.sampling_rate

df = pd.read_csv(SEGMENT_CSV)

emb_list, labels, subsets, seg_ids, participants = [], [], [], [], []
cache = {}

print("== Extracting Whisper Encoder embeddings ==")

for _, row in tqdm(df.iterrows(), total=len(df)):
    pid = str(row["participant"])
    start, stop = row["start"], row["stop"]
    label, subset, seg_id = row["target"], row["subset"], row["segment_id"]

    wav_path = f"{AUDIO_DIR}/{pid}_participant.wav"

    if wav_path not in cache:
        wav, sr = torchaudio.load(wav_path)
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        if sr != sr_target:
            wav = torchaudio.transforms.Resample(sr, sr_target)(wav)
        cache[wav_path] = wav
    else:
        wav = cache[wav_path]

    s = int(start * sr_target)
    e = int(stop * sr_target)
    seg = wav[:, s:e]

    inputs = processor.feature_extractor(seg.squeeze().numpy(), sampling_rate=sr_target, return_tensors="pt")
    inputs = {k: v.to(DEVICE) for k,v in inputs.items()}

    with torch.no_grad():
        encoder_out = model.encoder(inputs["input_features"])
        emb = encoder_out.last_hidden_state.mean(dim=1)  # mean pooling

    emb_list.append(emb.cpu())
    labels.append(label)
    subsets.append(subset)
    seg_ids.append(seg_id)
    participants.append(pid)

embeddings = torch.cat(emb_list, dim=0)
torch.save(
    {"embeddings": embeddings,
     "labels": torch.tensor(labels),
     "meta": {
         "subset": subsets,
         "segment_id": seg_ids,
         "participant": participants
     }},
    OUT_EMB_PT,
)

print("Saved:", OUT_EMB_PT)

