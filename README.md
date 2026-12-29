---
title: AI Crop Disease Detector
emoji: 🐠
colorFrom: pink
colorTo: gray
sdk: gradio
sdk_version: 6.33.0
python_version: "3.11"
app_file: app.py
pinned: false
license: mit
---

# AI Crop Disease Detector

An AI-powered Gradio application for classifying crop leaf diseases using a
TensorFlow CNN and rule-based expert guidance.

Supported crops: tomato, potato, and corn. Supported diagnoses: common rust,
northern leaf blight, early blight, late blight, tomato leaf mold, and healthy
leaves.

## Run locally

```bash
pip install -r requirements.txt
python app.py
```

Upload a clear leaf image, select crop type, growth stage, and recent weather,
then click **Diagnose Disease**.

## Automatic Hugging Face deployment

Pushing commits to the GitHub `main` branch runs the GitHub Actions workflow,
which syncs the repository to the Hugging Face Space
`Mehwish213/AI-Crop-Disease-Detector`.
