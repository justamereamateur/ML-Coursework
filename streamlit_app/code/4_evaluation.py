from sklearn.metrics import confusion_matrix, roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
import numpy as np
import pandas as pd

# all six models you already trained
models = {
    'Baseline Logistic Regression': lr_baseline,
    'Tuned Logistic Regression': grid_lr,
    'Baseline KNN': knn_baseline,
    'Tuned KNN': grid,
    'Baseline Naive Bayes': clf_nb,
    'Tuned Naive Bayes': grid_nb
}

rows = []

for name, model in models.items():
    y_pred = model.predict(X_test)           # predicted classes
    y_proba = model.predict_proba(X_test)    # predicted probabilities (needed for AUC)

    # 3x3 confusion matrix: rows = true class, columns = predicted class
    cm = confusion_matrix(y_test, y_pred, labels=model.classes_)

    # one class against the rest, for all 3 classes at once
    TP = np.diag(cm)                         # correct predictions of each class
    FN = cm.sum(axis=1) - TP                 # real class, predicted as something else
    FP = cm.sum(axis=0) - TP                 # predicted as this class, but really another
    TN = cm.sum() - (TP + FN + FP)           # everything else

    tpr = (TP / (TP + FN)).mean()            # average over the 3 classes (macro)
    tnr = (TN / (TN + FP)).mean()
    auc = roc_auc_score(y_test, y_proba, multi_class='ovr', average='macro', labels=model.classes_)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='macro', zero_division=0)
    rec = recall_score(y_test, y_pred, average='macro', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)

    rows.append([name, round(acc, 3), round(prec, 3), round(rec, 3), round(f1, 3), round(tpr, 3), round(tnr, 3), round(auc, 3)])

results = pd.DataFrame(rows, columns=['Model', 'Accuracy', 'Precision', 'Recall', 'F1', 'TPR', 'TNR', 'AUC'])
display(results)
