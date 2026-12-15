
import pandas as pd
import numpy as np
from sklearn import svm
from keras.models import Sequential
from keras.layers import Dense

# Mock data
X_train = np.random.rand(10, 38)
y_train = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])

# SVM
cls = svm.SVC(kernel='rbf', class_weight='balanced', probability=True)
cls.fit(X_train, y_train)
y_pred_svm = cls.predict(X_train[:2])
print(f"SVM pred type: {type(y_pred_svm[0])}, value: {y_pred_svm[0]}, as str: '{str(y_pred_svm[0])}'")

# ANN
model = Sequential()
model.add(Dense(1, input_dim=38, activation='sigmoid'))
model.compile(loss='binary_crossentropy', optimizer='adam')
model.fit(X_train, y_train, epochs=1, verbose=0)
y_pred_ann = model.predict(X_train[:2])
print(f"ANN pred type: {type(y_pred_ann[0])}, value: {y_pred_ann[0]}, as str: '{str(y_pred_ann[0])}'")
