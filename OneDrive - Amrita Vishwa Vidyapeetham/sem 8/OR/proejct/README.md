# Operation Research Project: Pneumonia Detection & Resource Allocation

## Project overview
This notebook trains a CNN on chest X‑ray images to detect pneumonia (binary classification), provides an inference function to predict a single image, and includes a small linear-programming demo that computes an optimal allocation of medical resources across regions.

## Contents
- `main.ipynb` — end-to-end Jupyter notebook: data loading/augmentation, model, training, evaluation, inference function, and LP demo.
- `chest_xray/` — dataset folder (train/test split with `NORMAL` and `PNEUMONIA` subfolders).

## Detailed description
1. Data pipeline: Uses Keras `ImageDataGenerator` to rescale and augment images (target size 256×256).
2. Model: A Sequential CNN with Conv2D / MaxPooling blocks, a Dense head with dropout, compiled with Adam and categorical cross-entropy.
3. Training: Model is trained in-notebook and validated on the provided test split; training hyperparameters (batch size, epochs) are configurable in the notebook.
4. Inference: `predict_outbreak(image_path)` loads a single image, normalizes it, runs the model, and returns a human-readable label.
5. Resource allocation demo: A small LP using `scipy.optimize.linprog` demonstrates distributing multiple resource types across regions while meeting minimum coverage constraints.

## Requirements
Recommended Python packages (create a virtualenv and install):

- Python 3.8+ (3.10/3.11 recommended)
- tensorflow (>=2.10)  # CPU or GPU build depending on your machine
- numpy
- scipy

You can create a simple `requirements.txt` like:
```
tensorflow
numpy
scipy
```

## How to run (quick)
1. Create and activate a virtual environment.
2. Install packages from `requirements.txt`.
3. Open `main.ipynb` in JupyterLab/Notebook and run the cells.

Notes:
- The dataset folder `chest_xray/` can be large; consider using Git LFS if you plan to push images to GitHub.
- If you have a GPU, install the GPU-enabled TensorFlow package and ensure CUDA/cuDNN are set up.

## Usage example (in-notebook)
- Train: run the training cell (`model.fit(...)`).
- Evaluate: run the evaluation cell to see test loss/accuracy.
- Predict: call `predict_outbreak(<path-to-image>)` to get a label.

## License & Acknowledgements
This repository contains instructional/demo code. Replace or extend the model and LP formulation as required for production use.

---
Generated and added by the local development assistant.