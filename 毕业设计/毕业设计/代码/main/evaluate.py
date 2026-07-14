import numpy as np
from sklearn.metrics import classification_report,confusion_matrix
import matplotlib.pyplot as plt

y_test = np.load("../predict/11totaltest.npy")
y_pred = np.load("../predict/11totalpred.npy")

cm = confusion_matrix(y_test, y_pred,labels=range(11))

class_recall = []
for i in range(11):
    TP = cm[i,i]
    FN = cm[i, :].sum() - TP  # 漏检数
    recall = TP / (TP + FN) if (TP + FN) != 0 else 0
    class_recall.append(recall)

print(classification_report(y_test, y_pred, target_names=[f"Class {i}" for i in range(11)]))