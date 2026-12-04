from sklearn.metrics import confusion_matrix, roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
import numpy as np
import pandas as pd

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
    y_pred = model.predict(X_test)           
    y_proba = model.predict_proba(X_test)    

    # 3x3 confusion matrix
    cm = confusion_matrix(y_test, y_pred, labels=model.classes_)

    # one class against the rest two
    TP = np.diag(cm)                         
    FN = cm.sum(axis=1) - TP                 
    FP = cm.sum(axis=0) - TP                 
    TN = cm.sum() - (TP + FN + FP)           

    tpr = (TP / (TP + FN)).mean()            
    tnr = (TN / (TN + FP)).mean()
    auc = roc_auc_score(y_test, y_proba, multi_class='ovr', average='macro', labels=model.classes_)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='macro', zero_division=0)
    rec = recall_score(y_test, y_pred, average='macro', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)

    rows.append([name, round(acc, 3), round(prec, 3), round(rec, 3), round(f1, 3), round(tpr, 3), round(tnr, 3), round(auc, 3)])

results = pd.DataFrame(rows, columns=['Model', 'Accuracy', 'Precision', 'Recall', 'F1', 'TPR', 'TNR', 'AUC'])
display(results)
