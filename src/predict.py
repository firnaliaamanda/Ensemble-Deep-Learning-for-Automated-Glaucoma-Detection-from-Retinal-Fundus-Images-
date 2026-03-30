import os
import cv2
import torch
import numpy as np
import pandas as pd
import albumentations as A

from tqdm import tqdm
from model import GlaucomaModel


device = "cuda" if torch.cuda.is_available() else "cpu"

# CONFIG
IMAGE_DIR = "data/images"
WEIGHT_DIR = "weights"

backbones = [
    "efficientnet_b0",
    "convnext_tiny",
    "swin_tiny_patch4_window7_224"
]

# TRANSFORM
transform = A.Compose([
    A.Resize(224,224)
])

# LOAD IMAGE
def load_image(path):

    img = cv2.imread(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    img = transform(image=img)["image"]

    img = torch.tensor(img).permute(2,0,1).float()/255.

    return img

# LOAD MODELS
def load_models():

    models = []

    for backbone in backbones:

        for fold in range(5):

            weight_path = f"{WEIGHT_DIR}/{backbone}_fold{fold}.pth"

            if not os.path.exists(weight_path):
                continue

            model = GlaucomaModel(backbone)

            model.load_state_dict(
                torch.load(weight_path, map_location=device)
            )

            model.to(device)
            model.eval()

            models.append(model)

            print("Loaded:", weight_path)

    return models

# PREDICT
def predict():

    models = load_models()

    image_names = os.listdir(IMAGE_DIR)

    results = []

    for name in tqdm(image_names):

        path = os.path.join(IMAGE_DIR, name)

        img = load_image(path)

        img = img.unsqueeze(0).to(device)

        preds = []

        with torch.no_grad():

            for model in models:

                pred = model(img)

                pred = torch.sigmoid(pred)

                preds.append(pred.item())

        final_pred = np.mean(preds)

        label = "GON+" if final_pred > 0.5 else "GON-"

        results.append([name,label])


    sub = pd.DataFrame(results, columns=["image name","label"])

    sub.to_csv("submission.csv", index=False)

    print("\nSubmission file saved → submission.csv")


if __name__ == "__main__":
    predict()