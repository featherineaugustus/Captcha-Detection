"""Reads the 5-character captchas in sampleCaptchas/ (one fixed font and layout).

Usage: python captcha.py IMAGE OUTPUT_TXT
"""

import sys

import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

CHARS = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'
char_to_idx = {c: i for i, c in enumerate(CHARS)}
idx_to_char = {i: c for i, c in enumerate(CHARS)}

IMAGE_SIZE = (30, 60)  # height, width
SLICE_WIDTH = 9

transform = transforms.Compose([
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])


class CNN_Model(nn.Module):
    def __init__(self, num_classes=len(CHARS)):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.dropout1 = nn.Dropout(0.25)
        self.fc1 = nn.Linear(9216, 128)
        self.dropout2 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.dropout2(x)
        return self.fc2(x)


def load_characters(image_path):
    """Crop, threshold and slice a captcha into 5 grayscale character images."""
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f'Could not read image: {image_path}')
    if img.shape != IMAGE_SIZE:
        raise ValueError(f'Expected a 60x30 image, got {img.shape[1]}x{img.shape[0]}')

    img = img[11:-9, 5:-11]
    _, img = cv2.threshold(img, 50, 255, cv2.THRESH_BINARY)
    return [img[:, i * SLICE_WIDTH:(i + 1) * SLICE_WIDTH] for i in range(5)]


class Captcha(object):
    def __init__(self, model_path='captcha_model.pth'):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = CNN_Model()
        self.model.load_state_dict(
            torch.load(model_path, map_location=self.device, weights_only=True))
        self.model.to(self.device)
        self.model.eval()

    def predict_character(self, img_array):
        """Predict a single character from a grayscale numpy image."""
        input_tensor = transform(Image.fromarray(img_array)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            return idx_to_char[self.model(input_tensor).argmax(dim=1).item()]

    def __call__(self, im_path, save_path):
        """Read the captcha at im_path, write the text to save_path and return it."""
        text = ''.join(self.predict_character(c) for c in load_characters(im_path))
        with open(save_path, 'w') as f:
            f.write(text)
        return text


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    print(Captcha()(sys.argv[1], sys.argv[2]))
