
import numpy as np
import pandas as pd
from sklearn import svm
from keras.models import Sequential
from keras.layers import Dense

# Mock data
X_train = np.random.rand(10, 38)
y_train = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])

# Simulate classifier selection logic
def test_detection(model, test_data):
    y_pred = model.predict(test_data)
    results = []
    for i in range(len(test_data)):
        prediction_val = y_pred[i]
        if isinstance(prediction_val, (list, np.ndarray)):
            prediction_val = prediction_val[0]
        
        is_attack = False
        if str(prediction_val) == '1' or prediction_val > 0.5:
            is_attack = True
        
        results.append(is_attack)
    return results

# Test SVM
print("Testing SVM Logic...")
cls_svm = svm.SVC(kernel='rbf', class_weight='balanced', probability=True)
cls_svm.fit(X_train, y_train)
svm_results = test_detection(cls_svm, X_train[:5])
print(f"SVM Results (First 5): {svm_results}")

# Test ANN
print("\nTesting ANN Logic...")
model_ann = Sequential()
model_ann.add(Dense(30, input_dim=38, activation='relu'))
model_ann.add(Dense(1, activation='sigmoid'))
model_ann.compile(loss='binary_crossentropy', optimizer='adam')
model_ann.fit(X_train, y_train, epochs=5, verbose=0)
ann_results = test_detection(model_ann, X_train[:5])
print(f"ANN Results (First 5): {ann_results}")

print("\nVerification Complete.")
