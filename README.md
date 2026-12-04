# Captcha Recognition Project

## Overview
This project implements a simple AI-based captcha recognition system that detects and predicts characters in 5-character captchas composed of uppercase letters (A-Z) and digits (0-9). The solution uses a Convolutional Neural Network (CNN) trained on a custom dataset and performs inference by segmenting the captcha image into individual characters and classifying each character separately.

## Features
- Handles fixed-length (5-character) captchas with consistent font, spacing, and colour scheme.
- Custom CNN model for character classification trained on user-provided labelled images.
- Image preprocessing including cropping, thresholding, and segmentation into individual character slices.
- Inference pipeline wrapped into a reusable `Captcha` class with a simple interface.
- Outputs predicted captcha text to a file for easy integration.

## Project Structure
```bash
├── sampleCaptchas
│   ├── data            # Character slices used for training
│   ├── input           # Captcha images
│   ├── output          # Correct text for each captcha
│   ├── pred            # Example output of the Captcha class
│   ├── data.csv        # Slice paths and labels
│   └── data_pred.csv   # Predictions on the training slices
├── captcha.py          # Model, preprocessing and the Captcha class
├── main.ipynb          # Data preparation and training
├── main.html           # HTML copy of the notebook
├── evaluate.py         # Accuracy on unseen captchas
├── test_captcha.py     # Tests
├── captcha_model.pth   # Trained CNN weights
└── requirements.txt
```

## Installation
```bash
git clone https://github.com/featherineaugustus/Captcha-Detection
cd Captcha-Detection
pip install -r requirements.txt
```

## Pipeline
1. Load the 60 × 30 image in grayscale.
2. Crop image on the top, bottom, left and right to only expose the 5 characters.
3. Threshold at 50, leaving black characters on white.
4. Slice into 5 parts, 9 pixels wide (the last is 8).
5. Perform character prediction for each of the 5 image parts.
6. Combine the predicted characters in sequence back into a string.
7. Return string as output.

## Usage
1. Training (see `main.ipynb`)
    - Prepare your dataset
    - Store captcha images in data/.
    - Create a CSV data.csv with columns path, value for each character image.
    - Run the training script to train the CNN model.
        - In this case, we are using a CNN_Model with 2 convolutional layer and 2 dense layers.
        - The images are resized to 28 X 28 and normalized before training.
        - The loss function is the Cross Entropy, and optimized with Adam
        - GPU may be enabled during training.

    - For this work, we take all the provided data to train the model, as some characters only have a single count for training purposes.
        - However, if we were to use a smaller epoch, some characters may be predicted wrongly.

2. Inference

   ```bash
   python captcha.py sampleCaptchas/input/input01.jpg output.txt
   ```

   or from Python:

   ```python
   from captcha import Captcha

   captcha = Captcha(model_path='captcha_model.pth')
   print(captcha('sampleCaptchas/input/input01.jpg', 'output.txt'))
   ```

## Code Explanation
All in `captcha.py`:
- `CNN_Model`: the CNN used for character classification.
- `load_characters`: reads, crops, thresholds and slices a captcha.
- `Captcha`: loads the model once, predicts a captcha and writes the text to a file.

## Evaluation

| Measured on | Characters | Whole captchas |
|---|---|---|
| Training images (saved model) | 100% | 26 of 26 |
| Unseen captchas (leave one out) | 95.4% (124 of 130) | 80.8% (21 of 26) |

The 100% figure only shows that the model memorised its training data. The second row is the better guide: `python evaluate.py` trains 26 models, each without one captcha, and tests on the one left out. It uses one random seed, so expect some variation.

Some characters appear only once, so they have no training example when their captcha is left out (4 such cases). The sample set is very small.

```bash
python -m unittest -v    # tests
python evaluate.py       # leave-one-out accuracy
```

## Scope
A learning exercise for one fixed, simple captcha style. It will not read other styles. Only use it where you have permission.

## Future Work
- Extend to handle variable-length captchas, symbols, and other language characters.
- Improve segmentation with more robust image processing.
- Use sequence models (e.g., RNNs, Transformers) for end-to-end captcha recognition.
- Incorporate data augmentation to improve model robustness.

