"""Leave-one-captcha-out accuracy: train on all captchas but one, test on that one.

This does not touch captcha_model.pth. Usage: python evaluate.py
"""

from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image

from captcha import CNN_Model, char_to_idx, idx_to_char, load_characters, transform

EPOCHS = 100
ROOT = Path('sampleCaptchas')


def tensors(path):
    return torch.stack([transform(Image.fromarray(c)) for c in load_characters(path)])


def main():
    torch.manual_seed(42)
    paths = sorted((ROOT / 'input').glob('*.jpg'))
    x = [tensors(p) for p in paths]
    labels = [(ROOT / 'output' / f'{p.stem.replace("input", "output")}.txt').read_text().strip()
              for p in paths]
    y = [torch.tensor([char_to_idx[c] for c in label]) for label in labels]

    right_chars = right_captchas = unseen = 0
    for held in range(len(paths)):
        train_x = torch.cat(x[:held] + x[held + 1:])
        train_y = torch.cat(y[:held] + y[held + 1:])
        model = CNN_Model()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        model.train()
        for _ in range(EPOCHS):
            for batch in torch.randperm(len(train_y)).split(64):
                optimizer.zero_grad()
                nn.functional.cross_entropy(model(train_x[batch]), train_y[batch]).backward()
                optimizer.step()
        model.eval()
        with torch.no_grad():
            pred = model(x[held]).argmax(dim=1)
        correct = int((pred == y[held]).sum())
        right_chars += correct
        right_captchas += correct == 5
        unseen += sum(int(c) not in train_y.tolist() for c in y[held])
        print(paths[held].name, labels[held], ''.join(idx_to_char[int(i)] for i in pred))

    total = 5 * len(paths)
    print(f'Characters: {right_chars}/{total} ({right_chars / total:.1%})')
    print(f'Whole captchas: {right_captchas}/{len(paths)} ({right_captchas / len(paths):.1%})')
    print(f'Characters with no training example when held out: {unseen}')


if __name__ == '__main__':
    main()
