# Paddy Leaf Disease Detection (Flask + Ensemble)

Production-ready scaffold for a web-based Paddy Leaf Disease Detection system using a CNN and a Vision Transformer (ViT) ensemble.

Quick start

1. Create a virtual environment and install dependencies:

```bash
python -m venv venv
venv\Scripts\activate  # Windows
pip install -r requirements.txt
```

2. Place your models in the top-level `models/` folder (sibling to this `project/` folder):
- `cnn_paddy_disease.h5`
- `vit_paddy_doctor_finetuned-1.pth`

3. Run the Flask app:

```bash
python app.py
```

Open http://localhost:5000 in a browser.

Notes
- The ViT model must be saved as a full TorchScript or full model object. If you only have a `state_dict`, you will need to reconstruct the architecture and load the state dict in `utils/model_loader.py`.
- Adjust `class_names` in `utils/model_loader.py` to match your model's output classes.

### User interface improvements
- The web UI now displays a **low confidence** warning when the ensemble's top prediction has a probability below 50 %. This helps alert users that the model may be unreliable on unusual or new images (e.g. photos from Google).
- A full probability breakdown for all 10 classes is shown on the results panel so that operators can inspect secondary predictions.
- Uploaded images are saved with a UUID‑prefixed filename and deleted immediately after inference. This guarantees each prediction uses the freshly uploaded picture and prevents any mistaken reuse of older files.
- The JavaScript now handles non‑JSON error responses gracefully, showing server output rather than crashing on invalid JSON. This avoids the `Unexpected token '<'` alert when the backend returns a 500 page.

