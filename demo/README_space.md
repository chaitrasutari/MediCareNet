---
title: MediCareNet
emoji: 🩺
colorFrom: red
colorTo: pink
sdk: gradio
app_file: demo/app.py
pinned: false
license: mit
---

# MediCareNet

Predicts 30-day hospital readmission from an EHR feature vector, and shows how
the decision threshold changes who gets flagged.

**The model here is trained on synthetic data.** The real one is tracked by DVC
against the UCI *Diabetes 130-US hospitals* dataset and is not committed, so the
probabilities in this demo describe an invented relationship, not readmission
risk. What the demo does show is the service, its input contract and the
threshold trade-off.

Source: https://github.com/chaitrasutari/MediCareNet
