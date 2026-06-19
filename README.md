# Deep Machine Learning Projects

This repository contains several Deep Machine Learning course projects completed in 2024 at Vilnius University. Each subdirectory corresponds to a separate assignment or milestone in the course, covering:

1. **L1-Classification** (Introductory classification task)
2. **L2-Classification** (Custom CNN classification with multiple classes)
3. **L3-Segmentation** (UNet-based image segmentation)
4. **L4-Time-Series-Forecasting** (LSTM-based hydrological forecasting)

> **Note**: The *Time Series Forecasting* task (`L4-Time-Series-Forecasting`) was implemented in collaboration with my coursemate Justas Zubavičius as our group project.

Below I describe each project’s objectives, data, methodology, and main code structure. Where relevant, I also reference the course requirements and how each project was evaluated.

> **Note on data & weights**: Trained model weights, virtual environments, and the
> datasets themselves (Cityscapes, CAMELS-GB) are **not** included in this
> repository — they are large and/or license-restricted. The notebooks and code
> document how to obtain and reproduce them.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [L1-Classification](#l1-classification)
3. [L2-Classification (Custom CNN)](#l2-classification-custom-cnn)
4. [L3-Segmentation](#l3-segmentation)
5. [L4-Time-Series-Forecasting](#l4-time-series-forecasting)
6. [Common Setup & Dependencies](#common-setup--dependencies)
7. [Additional Course Requirements](#additional-course-requirements)
8. [License & Credits](#license--credits)

---

## Project Overview

**Deep Machine Learning** at Vilnius University (VU) aimed to solidify knowledge in:

- Data loading, custom `Dataset` classes, and `DataLoader` usage (PyTorch).
- Building or fine-tuning advanced models (CNNs, UNet, LSTM) on various tasks:
  - **Image Classification** (both a simpler approach and a more advanced custom network).
  - **Image Segmentation** (UNet for multi-class segmentation).
  - **Time-Series Forecasting** (LSTM-based recurrent networks for hydrological data).

Each project folder contains:
- **`*.ipynb`** notebooks demonstrating the steps (data reading, model definition, training loops, evaluation).
- **Custom modules** (e.g., `model.py`, `dataset.py`, `utils.py`) for clarity.
- **Sample code** to load/split data, define transforms, create training loops, etc.

**Evaluation** was often based on how we:
- Correctly loaded and preprocessed data.
- Implemented or fine-tuned models (like ResNet, Custom CNN, UNet, LSTM).
- Calculated relevant metrics (accuracy, precision/recall, F1, IoU, Dice, MSE, MAE, RMSE, etc.).
- Possibly introduced advanced features (attention mechanisms, REST API endpoints, UI, etc.).
- Documented the solution and answered queries during course defense sessions.

---

## L1-Classification

**Folder:** `L1-Classification/`  
**Primary Notebook:** `classification.ipynb`

### Task Objectives
1. Practice **loading data** via custom or standard PyTorch datasets for a classification problem (small scale).
2. Use a **pre-trained** model (e.g., from torchvision) or a simpler model to classify images into a small number of categories.
3. Compute essential classification metrics:
   - **Accuracy**, **Precision**, **Recall**, **F1**.  
4. Demonstrate the effect of **threshold** changes on classification results (especially relevant for multi-label tasks or for fine-tuning the decision boundary).

### Notable Points
- The dataset or structure might come from a local folder (e.g., partial data from OpenImages or any chosen small dataset).
- The code includes:
  - Data transformation (resizing, normalization).
  - Setting up a `DataLoader` with a custom approach or standard approach.
  - Simple training/evaluation loops for classification metrics.

**Files**: In `L1-Classification`, the primary demonstration is inside `classification.ipynb`. This is an introductory example, so the code is not as extensive as the later tasks.

---

## L2-Classification (Custom CNN)

**Folder:** `L2-Classification/`  
**Key Files**:
- **`L2.ipynb`**: Main notebook with classification pipeline.
- **`custom_dataset.py`**: Implements `CustomImageDataset` for image loading from a folder structure.  
- **`custom_model.py`**: Defines a **CustomCNN** model with residual-like `BasicBlock`s.  
- **`basic_block.py`**: Contains the `BasicBlock` used in the custom CNN.  
- **`predictions.py`**: A **Flask**-based REST endpoint that loads the trained model and performs predictions on uploaded images.

### Task Requirements
1. Implement a **multi-class image classification** model for at least 3 chosen categories (e.g., "apple", "car", "person").
2. **Split** dataset into training/test sets (80/20 or similar).
3. Evaluate with:
   - Confusion Matrix,
   - Accuracy,
   - Precision/Recall/F1 per class,
   - Possibly threshold-based or multi-threshold reporting.
4. (Optionally) Provide a RESTful endpoint (`predictions.py`) so that an image can be uploaded for classification.

### Implementation & Steps
1. **`CustomImageDataset`**: 
   - Reads subfolders (one subfolder per class).
   - Converts images to RGB, applies transformations (resize, normalization).
   - Returns `(image_tensor, label)`.
2. **Model Architecture**: `CustomCNN`
   - Uses multiple `BasicBlock`s in a style reminiscent of ResNet blocks (though simplified).
   - Concludes with average pooling + a fully connected layer for 3 classes.
3. **Training**:
   - Common PyTorch loop with `CrossEntropyLoss`.
   - Optimizer: Adam with learning rate 0.001 (example).
   - Possibly a scheduler (StepLR).
4. **Evaluation**:
   - In the main training loop, we compute accuracy and store predictions/labels to compute precision, recall, F1 per class.
5. **REST API**:
   - `predictions.py` sets up a Flask server. 
   - Receives an image file, transforms it, infers with the trained model, and returns a JSON with the predicted class.

**Note**: This assignment covered not only training a model but also providing additional functionalities (like threshold experimentation or REST interface) for extra marks.

---

## L3-Segmentation

**Folder:** `L3-Segmentation/`  
**Key Files**:
- **`L3.ipynb`**: Main notebook demonstrating a **UNet** segmentation approach.
- **`dataset.py`**: `CityscapesDataset` class that loads images & segmentation masks from the [Cityscapes](https://www.cityscapes-dataset.com/) dataset.
- **`model.py`**: Implementation of a basic **UNet** with down/upsampling blocks.
- **`utils.py`**: Training loops (`train_fn`), checkpoint saving/loading, data loading helpers, and advanced metrics (Dice, Micro-F1, Macro-F1, confusion matrix for segmentation classes).

### Task Requirements
1. Perform **semantic segmentation** on at least 3 classes (though Cityscapes typically has many more).
2. Prepare separate training & validation sets.
3. Evaluate with:
   - **Dice** (similar to F1 for segmentation),
   - **Micro-F1** and **Macro-F1** across classes,
   - Possibly IoU or other relevant metrics.
4. Potential advanced features: REST API, interactive UI for mask overlay, etc.

### Highlights
- **UNet** structure with `DoubleConv` modules:
  - Down-sampling with MaxPool + double conv,
  - Up-sampling with Transpose Convolution + skip connections.
- **Cityscapes** masks come with “labelIds” that we convert to “trainIds” (some are ignored during evaluation).
- **Metrics**: We compute confusion matrices across classes for each pixel, then derive precision, recall, F1, Dice, etc.

**Implementation**:  
- We used **Albumentations** for transforms (`A.Resize`, `A.Normalize`, etc.) and PyTorch for the segmentation network.
- The training loop uses a standard cross-entropy with `ignore_index=255`.

---

## L4-Time-Series-Forecasting

**Folder:** `L4-Time-Series-Forecasting/`  
**Key Files**:
- **`GP.ipynb`, `GP2.ipynb`**: Notebooks demonstrating different LSTM-based approaches (bidirectional LSTM with attention, single LSTM with attention, etc.).
- **`dataset.py`**: `CAMELSDataset`, specialized for the **CAMELS-GB** hydrological dataset (multiple meteorological/hydrological variables).
- **`model.py`**: Contains **AlphaLSTMModel**, **LSTMAttentionModel**, etc., showing different LSTM variants (bidirectional, single-direction, attention).
- **`utils.py`**: Common functions for data normalization, plotting losses, computing error metrics (MAE, RMSE), etc.

### Task Requirements
1. Build a **time series forecasting** model for hydrological/meteorological data from the **CAMELS-GB** dataset (involves precipitation, temperature, discharge, etc.).
2. Possibly test multiple LSTM architectures:
   - BiLSTM + attention,
   - Single LSTM + attention,
   - Basic LSTM, etc.
3. Evaluate predictions with:
   - **MSE**, **MAE**, **RMSE**,
   - Possibly a discussion of time series-specific concerns (like sequences of length 30, 70/15/15 train/val/test splits).
4. (Optionally) produce a short technical “paper” summarizing the approach, model architecture, training curves, final metrics (MAE, RMSE).

### Implementation Outline
- **Data**: 
  - Download [CAMELS-GB data](https://catalogue.ceh.ac.uk/documents/8344e4f3-d2ea-44f5-8afa-86d2987543a9).
  - Each row includes 10+ features (e.g., precipitation, temperature, etc.) plus a date index.
  - Fill missing data with forward/backfill, standard-scaling the final data.
- **`CAMELSDataset`**: Creates sequences of length `seq_len=30`, then the next time step is the label. So each item is `(sequence, label)`.
- **Model**:
  - `AlphaLSTMModel`: BiLSTM + an `Attention` submodule that learns attention scores over each time step.
  - `LSTMAttentionModel`: Single-directional LSTM + attention.
- **Training**:
  - MSE (or L1) loss.  
  - Adam optimizer.  
  - Best model checkpointing based on validation loss.
- **Results**:
  - The notebooks show training/validation curves, final test performance in terms of MSE, MAE, RMSE. 
  - We often see a slight improvement of attention-based models or bidirectional LSTM.

**Collaboration**:  
- This was done as a group assignment (with collaborator Justas Zubavicius).  
- We wrote a brief *LaTeX report* discussing the results and comparing the two LSTM variants.

---

## Common Setup & Dependencies

All projects use:

- **Python 3.7+**
- **PyTorch** for neural networks (`torch` and `torch.nn`, plus `DataLoader`, etc.).
- **torchvision** for transformations / pretrained models (some tasks).
- **Albumentations** for advanced data augmentation (L3).
- **scipy / scikit-learn** for data transformations, metrics, or standard scaling.
- **Matplotlib**, **Seaborn** for plotting curves, confusion matrices, etc.
- (Optional) **Flask** for REST endpoints (L2, `predictions.py`).
- (Optional) **cityscapesscripts** for label handling in L3.

**Installation**:
```
pip install torch torchvision torchaudio
pip install numpy pandas matplotlib seaborn albumentations
pip install scikit-learn flask Pillow cityscapesscripts
```
(Adjust or omit packages depending on each subproject.)

---

## Additional Course Requirements

- **L1** was a minimal classification to confirm basic data loading + pre-trained model usage.
- **L2** was a deeper classification approach with a custom CNN and up to 3 chosen classes from OpenImages.
- **L3** required a segmentation approach, with at least 3 semantic classes, using metrics like Dice, F1, etc. 
- **L4** was a team-based approach focusing on advanced RNN architectures for time-series. We used **CAMELS-GB** dataset to forecast hydrologically relevant variables.
- **HPC Usage**: L3 and L4 tasks were run on the Vilnius University HPC cluster for faster training.

All solutions were defended in lab sessions, where we had to explain our code and modify it upon request.

---

## License & Credits

These solutions are primarily for academic demonstration in the “Deep Machine Learning” course, VU 2024. Each subproject contains code, notebooks, and references to data sets:
- **OpenImages** for classification tasks,
- **Cityscapes** for segmentation,
- **CAMELS-GB** for time-series.

### Authors
- **Patrikas Merkelis** (L1, L2, L3, L4)
- **Justas Zubavičius** (L4)

Use or adaptation of this code should acknowledge the original authors.

