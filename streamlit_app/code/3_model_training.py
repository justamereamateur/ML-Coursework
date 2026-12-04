# Part D First Algorythm choice: Logistic Regression

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.pipeline import Pipeline


# Baseline Logistic Regression model
lr_baseline = Pipeline([
    ('prep', preprocess_motor),
    ('model', LogisticRegression(max_iter=2000))   # CHANGED: max_iter raised so the solver converges
])

lr_baseline.fit(X_train, y_train)
y_pred_lr_base = lr_baseline.predict(X_test)

acc_lr_b = accuracy_score(y_test, y_pred_lr_base)
prec_lr_b = precision_score(y_test, y_pred_lr_base, average='macro', zero_division=0)  # CHANGED: average='macro'
rec_lr_b = recall_score(y_test, y_pred_lr_base, average='macro', zero_division=0)      # CHANGED
f1_lr_b = f1_score(y_test, y_pred_lr_base, average='macro', zero_division=0)           # CHANGED

print('Baseline Logistic Regression metrics:')
print('Accuracy:', round(acc_lr_b, 3))
print('Precision:', round(prec_lr_b, 3))
print('Recall:', round(rec_lr_b, 3))
print('F1:', round(f1_lr_b, 3))

cm = confusion_matrix(y_test, y_pred_lr_base, labels=lr_baseline.classes_)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=lr_baseline.classes_)
disp.plot()
plt.title('Baseline Logistic Regression Confusion Matrix')
plt.show()

###########################################################

from sklearn.model_selection import GridSearchCV, StratifiedKFold

param_grid_lr = {
    'model__C': [0.01, 0.1, 1, 10, 100]      # inverse regularisation strength
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

lr_pipe = Pipeline([
    ('prep', preprocess_motor),
    ('model', LogisticRegression(max_iter=2000))
])

grid_lr = GridSearchCV(lr_pipe, param_grid_lr, cv=cv, n_jobs=-1, scoring='f1_macro')   # CHANGED: f1_macro
grid_lr.fit(X_train, y_train)

print('Best params:', grid_lr.best_params_)
print('Best CV F1 (macro):', round(grid_lr.best_score_, 3))

y_pred_lr_tuned = grid_lr.predict(X_test)
acc_lr_t = accuracy_score(y_test, y_pred_lr_tuned)
prec_lr_t = precision_score(y_test, y_pred_lr_tuned, average='macro', zero_division=0)
rec_lr_t = recall_score(y_test, y_pred_lr_tuned, average='macro', zero_division=0)
f1_lr_t = f1_score(y_test, y_pred_lr_tuned, average='macro', zero_division=0)

print('Tuned Logistic Regression metrics:')
print('Accuracy:', round(acc_lr_t, 3))
print('Precision:', round(prec_lr_t, 3))
print('Recall:', round(rec_lr_t, 3))
print('F1:', round(f1_lr_t, 3))

cm = confusion_matrix(y_test, y_pred_lr_tuned, labels=grid_lr.classes_)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=grid_lr.classes_)
disp.plot()
plt.title('Tuned Logistic Regression Confusion Matrix')
plt.show()

# Part D: Second Algorythm Choice: K-Nearest Neigbours

from sklearn.neighbors import KNeighborsClassifier

# Baseline KNN model
knn_baseline = Pipeline([
    ('prep', preprocess_motor),
    ('model', KNeighborsClassifier())
])

knn_baseline.fit(X_train, y_train)
y_pred_base = knn_baseline.predict(X_test)

acc_b = accuracy_score(y_test, y_pred_base)
prec_b = precision_score(y_test, y_pred_base, average='macro', zero_division=0)   # CHANGED: average='macro'
rec_b = recall_score(y_test, y_pred_base, average='macro', zero_division=0)       # CHANGED
f1_b = f1_score(y_test, y_pred_base, average='macro', zero_division=0)            # CHANGED

print('Baseline KNN metrics:')
print('Accuracy:', round(acc_b, 3))
print('Precision:', round(prec_b, 3))
print('Recall:', round(rec_b, 3))
print('F1:', round(f1_b, 3))

cm = confusion_matrix(y_test, y_pred_base, labels=knn_baseline.classes_)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=knn_baseline.classes_)
disp.plot()
plt.title('Baseline KNN Confusion Matrix')
plt.show()

#############################################################

param_grid = {
    'model__n_neighbors': range(1, 31, 2),
    'model__weights': ['uniform', 'distance'],
    'model__p': [1, 2]  # Manhattan vs Euclidean
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

knn_pipe = Pipeline([
    ('prep', preprocess_motor),
    ('model', KNeighborsClassifier())
])

grid = GridSearchCV(knn_pipe, param_grid, cv=cv, n_jobs=-1, scoring='f1_macro')   # CHANGED: f1_macro
grid.fit(X_train, y_train)

print('Best params:', grid.best_params_)
print('Best CV F1 (macro):', round(grid.best_score_, 3))

y_pred_tuned = grid.predict(X_test)
acc_t = accuracy_score(y_test, y_pred_tuned)
prec_t = precision_score(y_test, y_pred_tuned, average='macro', zero_division=0)
rec_t = recall_score(y_test, y_pred_tuned, average='macro', zero_division=0)
f1_t = f1_score(y_test, y_pred_tuned, average='macro', zero_division=0)

print('Tuned KNN metrics:')
print('Accuracy:', round(acc_t, 3))
print('Precision:', round(prec_t, 3))
print('Recall:', round(rec_t, 3))
print('F1:', round(f1_t, 3))

cm = confusion_matrix(y_test, y_pred_tuned, labels=grid.classes_)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=grid.classes_)
disp.plot()
plt.title('Tuned KNN Confusion Matrix')
plt.show()

# Part D Third Algorythm Choice: Gaussian Naive Bayes

from sklearn.naive_bayes import GaussianNB

# For GaussianNB we need dense features (OneHotEncoder(sparse_output=False) already gives that)
clf_nb = Pipeline([
    ('prep', preprocess_motor),
    ('nb', GaussianNB())
])

clf_nb.fit(X_train, y_train)

y_pred_nb = clf_nb.predict(X_test)
acc_nb_b = accuracy_score(y_test, y_pred_nb)
prec_nb_b = precision_score(y_test, y_pred_nb, average='macro', zero_division=0)   # CHANGED: average='macro'
rec_nb_b = recall_score(y_test, y_pred_nb, average='macro', zero_division=0)       # CHANGED
f1_nb_b = f1_score(y_test, y_pred_nb, average='macro', zero_division=0)            # CHANGED

print('Naive Bayes (GaussianNB) metrics:')
print('Accuracy:', round(acc_nb_b, 3))
print('Precision:', round(prec_nb_b, 3))
print('Recall:', round(rec_nb_b, 3))
print('F1:', round(f1_nb_b, 3))

cm = confusion_matrix(y_test, y_pred_nb, labels=clf_nb.classes_)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=clf_nb.classes_)
disp.plot()
plt.title('Naive Bayes Confusion Matrix (Motorbike accidents)')
plt.show()

##################################################################

import numpy as np

param_grid_nb = {
    'nb__var_smoothing': np.logspace(-9, -1, 9)
}

nb_pipe = Pipeline([
    ('prep', preprocess_motor),
    ('nb', GaussianNB())
])

grid_nb = GridSearchCV(nb_pipe, param_grid_nb, cv=cv, n_jobs=-1, scoring='f1_macro')
grid_nb.fit(X_train, y_train)

print('Best params:', grid_nb.best_params_)
print('Best CV F1 (macro):', round(grid_nb.best_score_, 3))

y_pred_nb_tuned = grid_nb.predict(X_test)
acc_nb_t = accuracy_score(y_test, y_pred_nb_tuned)
prec_nb_t = precision_score(y_test, y_pred_nb_tuned, average='macro', zero_division=0)
rec_nb_t = recall_score(y_test, y_pred_nb_tuned, average='macro', zero_division=0)
f1_nb_t = f1_score(y_test, y_pred_nb_tuned, average='macro', zero_division=0)

print('Tuned Naive Bayes metrics:')
print('Accuracy:', round(acc_nb_t, 3))
print('Precision:', round(prec_nb_t, 3))
print('Recall:', round(rec_nb_t, 3))
print('F1:', round(f1_nb_t, 3))

cm = confusion_matrix(y_test, y_pred_nb_tuned, labels=grid_nb.classes_)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=grid_nb.classes_)
disp.plot()
plt.title('Tuned Naive Bayes Confusion Matrix')
plt.show()

# Inference example: predict the severity of 5 unseen test rows with the tuned KNN model
sample = X_test.head(5)
inference = pd.DataFrame({'Actual': y_test.head(5).values,
                          'Predicted (tuned KNN)': grid.predict(sample)})
display(inference)
