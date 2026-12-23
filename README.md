# PlantGuard AI — Multi-crop Leaf Disease Detection

A complete computer-vision project using OpenCV, TensorFlow/Keras MobileNetV2,
scikit-learn and Streamlit.

## What it does

- Accepts a leaf image in a browser.
- Resizes the RGB image using OpenCV.
- Predicts one of the classes represented in the training dataset.
- Shows the top five predicted classes and model scores.
- Evaluates on a held-out test set with a classification report and confusion matrix.

**Important:** This is an image-classification prototype, not a definitive plant
diagnostic tool. A softmax score is not a calibrated probability. Performance
on controlled PlantVillage images may not transfer to real farm photographs.

## 1. Dataset

Suggested dataset: PlantVillage.

- GitHub: https://github.com/spMohanty/PlantVillage-Dataset
- Kaggle: https://www.kaggle.com/datasets/emmarex/plantdisease

Download the dataset and extract it. The source must contain one folder per class,
with images directly inside each class folder. For example:

```text
PlantVillage/
  Tomato___Early_blight/
    image1.JPG
    image2.JPG
  Tomato___Late_blight/
  Tomato___healthy/
  Potato___Early_blight/
  Potato___Late_blight/
  Potato___healthy/
  Pepper,_bell___Bacterial_spot/
  Pepper,_bell___healthy/
```

The dataset may contain more classes. The scripts discover class folders
automatically; they do not hard-code crop names.

## 2. Environment setup

Python 3.10 or 3.11 is recommended. TensorFlow support varies by operating
system and Python version. On Windows, use a supported TensorFlow/Python
combination or WSL2. A GPU is optional; CPU training will be slower.

```bash
python -m venv .venv
```

Activate it:

Windows PowerShell:
```powershell
.venv\Scripts\Activate.ps1
```

macOS/Linux:
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Split the dataset

From the project root:

```bash
python src/split_dataset.py --source "PATH/TO/PlantVillage" --output data/split
```

This creates a stratified-by-class random split of approximately 70% train,
15% validation and 15% test:

```text
data/split/
  train/<class>/
  val/<class>/
  test/<class>/
```

The split script copies images and keeps the source dataset unchanged.
Do not use test images for tuning or training. For rigorous evaluation, check
for duplicate or near-duplicate images across splits before reporting results.

## 4. Train

```bash
python src/train.py --data data/split --artifacts artifacts
```

Default training:
- Image size: 224 × 224
- Batch size: 32
- Stage 1: train the classification head
- Stage 2: fine-tune the final 30 MobileNetV2 layers
- Early stopping and learning-rate reduction

Outputs:
```text
artifacts/
  best_model.keras
  plantguard_model.keras
  class_names.json
```

For a smaller machine, try:
```bash
python src/train.py --batch-size 16 --head-epochs 8 --fine-tune-epochs 4
```

## 5. Evaluate

Run only after training:

```bash
python src/evaluate.py --data data/split --artifacts artifacts
```

Outputs:
- Test accuracy in terminal
- `artifacts/classification_report.txt`
- `artifacts/confusion_matrix.png`

Report macro-F1 and per-class precision/recall as well as accuracy, especially
if class counts are imbalanced. A high test score on PlantVillage does not
establish field performance.

## 6. Run the web application

```bash
streamlit run app.py
```

Streamlit opens the application in your browser. Upload a JPG, JPEG, PNG or
WEBP image and select **Analyze leaf**.

## 7. Deployment — Streamlit Community Cloud

1. Push this project to a GitHub repository.
2. Include `app.py`, `src/`, `requirements.txt`, and `README.md`.
3. Train the model locally or in a suitable training environment.
4. Put `plantguard_model.keras` and `class_names.json` in `artifacts/`.
5. If the model is too large for GitHub, use Git LFS or download it from object
   storage during deployment. Do not commit huge datasets to the repository.
6. In Streamlit Community Cloud, create an app from the repository and set
   the main file path to `app.py`.
7. Check the deployed app logs and verify predictions with unseen images.

The deployed environment must have enough memory for TensorFlow and the model.
For larger models or production traffic, use a dedicated inference service
instead of relying on a free Streamlit instance.

## 8. Recommended improvements before real-world use

- Collect and label field images from different phones, lighting, backgrounds,
  plant ages and geographic regions.
- Keep a geographically and temporally separate field test set.
- Add out-of-distribution detection; the current classifier always chooses one
  of its known classes.
- Calibrate confidence on a validation set.
- Add Grad-CAM visual explanations to inspect which image regions influence
  predictions.
- Have an agronomist validate disease labels and any treatment guidance.
- Do not automatically recommend pesticides from this classifier.

## Project tree

```text
PlantGuard_AI/
  app.py
  requirements.txt
  README.md
  .gitignore
  src/
    split_dataset.py
    train.py
    evaluate.py
  data/                 # generated locally; do not upload to GitHub
  artifacts/            # generated by training
```
