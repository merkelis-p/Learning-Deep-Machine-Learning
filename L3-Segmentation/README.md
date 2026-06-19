# L3 — Semantic Segmentation (UNet on Cityscapes)

Semantic segmentation of street scenes using a UNet trained on the
[Cityscapes](https://www.cityscapes-dataset.com/) dataset. The folder contains
both the training/evaluation code and a small Flask web demo for running the
trained model on images.

## Contents

| File / folder            | Description                                                        |
| ------------------------ | ----------------------------------------------------------------- |
| `L3.ipynb`               | Main notebook: data loading, UNet training, evaluation, metrics.  |
| `model.py`               | UNet implementation (`DoubleConv`, down/up blocks, skip joins).   |
| `dataset.py`             | `CityscapesDataset` — loads images and segmentation masks.        |
| `utils.py`               | Training loop, checkpoint I/O, metrics (Dice, micro/macro F1).    |
| `verify_colors.py`       | Reference Cityscapes class names and color palette.               |
| `app.py`                 | Flask web demo: REST API + browser UI for running inference.      |
| `static/`                | Front-end (HTML/CSS/JS) for the web demo.                         |
| `start.sh`               | Convenience script: creates venv, installs deps, starts server.   |
| `requirements.txt`       | Python dependencies for the web demo.                             |

## Metrics

The notebook computes per-pixel confusion matrices across classes and derives
precision, recall, F1, and Dice. Training uses cross-entropy with
`ignore_index=255` for void/unlabeled pixels.

## Web demo

The demo serves a browser UI and a small REST API for running the UNet on an
uploaded image.

### Run it

```bash
./start.sh
# or manually:
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python3 app.py
```

Then open <http://localhost:4470>.

### API

| Method | Endpoint        | Description                                            |
| ------ | --------------- | ----------------------------------------------------- |
| POST   | `/api/predict`  | Upload an image, returns the colored segmentation mask and per-class coverage. |
| GET    | `/api/health`   | Model / device status.                                |

```bash
curl -X POST -F "file=@street.png" http://localhost:4470/api/predict
```

## Notes

- The trained weights (`checkpoint.pth.tar`, ~355 MB) and the Cityscapes image
  data (`frankfurt/`, `frankfurt-val/`) are **not** committed — they exceed
  GitHub's file-size limits and the Cityscapes license forbids redistribution.
  Download Cityscapes from the official site and place your own checkpoint here
  to reproduce the demo.
- The model outputs the 19 Cityscapes training classes (`trainId` mapping).
