import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    auc
)

# LOAD DATA

# ground truth label
gt = pd.read_csv("data/Labels.csv", sep=";")
gt.columns = gt.columns.str.strip().str.lower()

# prediction hasil model
pred = pd.read_csv("submission.csv")
pred.columns = pred.columns.str.strip().str.lower()

# ubah label ke angka
gt["label"] = gt["label"].map({"GON+":1,"GON-":0})
pred["label"] = pred["label"].map({"GON+":1,"GON-":0})

# gabungkan berdasarkan image name
df = gt.merge(pred, on="image name", suffixes=("_true","_pred"))

y_true = df["label_true"]
y_pred = df["label_pred"]

# CONFUSION MATRIX
cm = confusion_matrix(y_true, y_pred)

tn, fp, fn, tp = cm.ravel()

print("\nConfusion Matrix Summary")
print("-----------------------")
print("True Positive:", tp)
print("True Negative:", tn)
print("False Positive:", fp)
print("False Negative:", fn)

print("\nClassification Report")
print(classification_report(y_true,y_pred))

# CONFUSION MATRIX PLOT
plt.figure()

plt.imshow(cm)

plt.title("Confusion Matrix")

plt.xticks([0,1],["GON-","GON+"])
plt.yticks([0,1],["GON-","GON+"])

for i in range(2):
    for j in range(2):
        plt.text(j,i,cm[i,j],ha="center",va="center")

plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()
plt.savefig("confusion_matrix.png")

print("\nConfusion matrix saved → confusion_matrix.png")

# ROC CURVE
# pakai probability dummy (karena submission hanya label)
# jika punya probability model, gunakan itu

fpr, tpr, _ = roc_curve(y_true, y_pred)

roc_auc = auc(fpr,tpr)

plt.figure()

plt.plot(fpr,tpr,label="AUC = %0.3f"%roc_auc)

plt.plot([0,1],[0,1],"--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.title("ROC Curve")

plt.legend(loc="lower right")

plt.savefig("roc_curve.png")

print("ROC curve saved → roc_curve.png")