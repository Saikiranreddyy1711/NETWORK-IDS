import os
import tkinter
from tkinter import END, Button, Label, Scrollbar, Text, filedialog, messagebox

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn import svm
try:
    from tensorflow.keras.layers import Dense, Input
    from tensorflow.keras.models import Sequential
except ImportError:
    from keras.layers import Dense, Input
    from keras.models import Sequential


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CLEAN_DATASET = os.path.join(BASE_DIR, "clean.txt")
DATASET_DIR = os.path.join(BASE_DIR, "NSL-KDD-Dataset")

main = tkinter.Tk()
main.title("DETECTION OF NETWORK INTRUSION USING DCGAN:SEMI-SUPERVISED APPROACH")
main.geometry("1300x1200")

filename = ""
balance_data = None
X = None
Y = None
X_train = None
X_test = None
y_train = None
y_test = None
scaler = None
svm_acc = 0.0
ann_acc = 0.0
classifier = None

columns = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label"
]
NUMERIC_INDICES = [i for i in range(41) if i not in (1, 2, 3)]


def isfloat(value):
    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False


def splitdataset(data):
    X = data.iloc[:, :-1].to_numpy(dtype=float)
    Y = data.iloc[:, -1].to_numpy(dtype=int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, Y, test_size=0.2, random_state=42, stratify=Y
    )
    return X, Y, X_train, X_test, y_train, y_test


def upload():
    global filename
    text.delete("1.0", END)
    selected = filedialog.askopenfilename(
        initialdir=DATASET_DIR,
        title="Select NSL-KDD Dataset",
        filetypes=(("Text/CSV files", "*.txt *.csv"), ("All files", "*.*"))
    )
    if not selected:
        return
    filename = selected
    pathlabel.config(text=filename)
    text.insert(END, "Dataset loaded\n\n")


def preprocess():
    global filename, balance_data

    text.delete("1.0", END)
    if not filename:
        messagebox.showwarning("Preprocessing", "Upload a dataset first.")
        return

    try:
        probe = pd.read_csv(filename, nrows=2)
        if "duration" in probe.columns:
            raw = pd.read_csv(filename)
        else:
            raw = pd.read_csv(filename, header=None, names=columns)

        if raw.shape[1] != 42:
            raise ValueError("Expected 42 columns: 41 NSL-KDD features and one label.")

        numeric_data = {}
        for index in NUMERIC_INDICES:
            name = columns[index]
            numeric_data[name] = pd.to_numeric(raw.iloc[:, index], errors="coerce")

        clean = pd.DataFrame(numeric_data)
        labels = raw.iloc[:, 41].astype(str).str.strip().str.lower()
        clean["Label"] = labels.apply(lambda value: 0 if value == "normal" else 1)
        clean = clean.dropna()

        if clean.empty:
            raise ValueError("No valid numeric rows remain after preprocessing.")

        clean.to_csv(CLEAN_DATASET, index=False)
        balance_data = clean

        text.insert(END, "Removed non-numeric and categorical fields; saved inside clean.txt\n\n")
        text.insert(END, "Dataset Information\n\n")
        text.insert(END, clean.to_string(index=False) + "\n\n")
        text.insert(END, "Valid rows: " + str(len(clean)) + "\n")
        text.insert(END, "Normal/Attack distribution: " + str(clean["Label"].value_counts().to_dict()) + "\n")
    except Exception as error:
        messagebox.showerror("Preprocessing Error", str(error))


def generateModel():
    text.delete("1.0", END)
    global balance_data, X, Y, X_train, X_test, y_train, y_test, scaler

    if not os.path.exists(CLEAN_DATASET):
        messagebox.showwarning("Training", "Preprocess the dataset first.")
        return

    try:
        balance_data = pd.read_csv(CLEAN_DATASET)
        if "Label" not in balance_data.columns:
            raise ValueError("clean.txt does not contain a Label column.")

        X, Y, X_train, X_test, y_train, y_test = splitdataset(balance_data)
        if len(np.unique(Y)) < 2:
            raise ValueError("The dataset must contain both normal and attack samples.")

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        text.insert(END, "Train & Test Model Generated\n\n")
        text.insert(END, "Total Dataset Size : " + str(len(balance_data)) + "\n")
        text.insert(END, "Split Training Size : " + str(len(X_train)) + "\n")
        text.insert(END, "Split Test Size : " + str(len(X_test)) + "\n")
    except Exception as error:
        messagebox.showerror("Model Generation Error", str(error))


def prediction(X_test, cls):
    y_pred = cls.predict(X_test)
    for i in range(len(X_test)):
        print("X=%s, Predicted=%s" % (X_test[i], y_pred[i]))
    return y_pred


def cal_accuracy(y_test, y_pred, details):
    accuracy = accuracy_score(y_test, y_pred) * 100
    text.insert(END, details + "\n\n")
    text.insert(END, "Accuracy : " + str(accuracy) + "\n\n")
    text.insert(END, "Classification Report\n" + classification_report(y_test, y_pred, target_names=["Normal", "Attack"]) + "\n")
    text.insert(END, "Confusion Matrix\n" + str(confusion_matrix(y_test, y_pred)) + "\n\n")
    return accuracy


def runSVM():
    text.delete("1.0", END)
    global svm_acc, classifier

    if X_train is None or X_test is None:
        messagebox.showwarning("SVM", "Generate the training model first.")
        return

    try:
        text.insert(END, "Total Features : " + str(X_train.shape[1]) + "\n")
        text.insert(END, "Features set after preprocessing : " + str(X_train.shape[1]) + "\n\n")
        cls = svm.SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=42)
        cls.fit(X_train, y_train)
        text.insert(END, "Prediction Results\n\n")
        prediction_data = prediction(X_test, cls)
        svm_acc = cal_accuracy(y_test, prediction_data, "SVM Accuracy, Classification Report & Confusion Matrix")
        classifier = cls
    except Exception as error:
        messagebox.showerror("SVM Error", str(error))


def runANN():
    text.delete("1.0", END)
    global ann_acc, classifier

    if X_train is None or X_test is None:
        messagebox.showwarning("ANN", "Generate the training model first.")
        return

    try:
        np.random.seed(42)
        text.insert(END, "Total Features : " + str(X_train.shape[1]) + "\n")
        text.insert(END, "Features set after preprocessing : " + str(X_train.shape[1]) + "\n\n")

        model = Sequential([
            Input(shape=(X_train.shape[1],)),
            Dense(30, activation="relu"),
            Dense(25, activation="relu"),
            Dense(1, activation="sigmoid")
        ])
        model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])
        model.fit(X_train, y_train, epochs=50, batch_size=32, validation_split=0.1, verbose=0)

        probabilities = model.predict(X_test, verbose=0).reshape(-1)
        y_pred = (probabilities >= 0.5).astype(int)
        ann_acc = cal_accuracy(y_test, y_pred, "ANN Test Accuracy, Classification Report & Confusion Matrix")
        classifier = model
    except Exception as error:
        messagebox.showerror("ANN Error", str(error))


def read_test_features(test_file):
    probe = pd.read_csv(test_file, nrows=2)
    if "duration" in probe.columns:
        raw = pd.read_csv(test_file)
    else:
        raw = pd.read_csv(test_file, header=None)

    if raw.shape[1] == 42:
        numeric = raw.iloc[:, NUMERIC_INDICES].copy()
        numeric.columns = [columns[i] for i in NUMERIC_INDICES]
    elif raw.shape[1] == 38:
        numeric = raw.copy()
        if "Label" in numeric.columns:
            numeric = numeric.drop(columns=["Label"])
        if numeric.shape[1] != 38:
            raise ValueError("Test data must contain 38 feature columns.")
        numeric.columns = [columns[i] for i in NUMERIC_INDICES]
    elif raw.shape[1] == 39 and "Label" in raw.columns:
        numeric = raw.drop(columns=["Label"])
        numeric.columns = [columns[i] for i in NUMERIC_INDICES]
    else:
        raise ValueError("Test data must contain 38 feature columns or 42 raw NSL-KDD columns.")

    numeric = numeric.apply(pd.to_numeric, errors="coerce")
    if numeric.isna().all().all():
        raise ValueError("Test file contains no valid numeric features.")
    numeric = numeric.fillna(0)

    if scaler is None:
        raise RuntimeError("Generate the training model before detecting attacks.")
    return scaler.transform(numeric.to_numpy(dtype=float))


def detectAttack():
    text.delete("1.0", END)
    global classifier

    if classifier is None:
        messagebox.showwarning("Detection", "Run SVM or ANN first.")
        return

    test_file = filedialog.askopenfilename(
        initialdir=DATASET_DIR,
        title="Select Test Dataset",
        filetypes=(("Text/CSV files", "*.txt *.csv"), ("All files", "*.*"))
    )
    if not test_file:
        return

    try:
        test = read_test_features(test_file)
        if hasattr(classifier, "predict_proba"):
            y_pred = classifier.predict(test)
        else:
            y_pred = (classifier.predict(test, verbose=0).reshape(-1) >= 0.5).astype(int)

        text.insert(END, test_file + " test file loaded\n")
        original = pd.read_csv(test_file)
        for i, prediction_val in enumerate(y_pred):
            row = original.iloc[i].tolist()
            result = "Infected. Detected Anomaly Signatures" if int(prediction_val) == 1 else "Normal Signatures"
            text.insert(END, "X=%s, Predicted=%s" % (row, result) + "\n\n")
    except Exception as error:
        messagebox.showerror("Detection Error", str(error))


def graph():
    if svm_acc == 0.0 and ann_acc == 0.0:
        messagebox.showwarning("Graph", "Run SVM or ANN first.")
        return

    height = [svm_acc, ann_acc]
    bars = ("SVM Accuracy", "ANN Accuracy")
    y_pos = np.arange(len(bars))
    plt.bar(y_pos, height)
    plt.ylim(0, 100)
    plt.xticks(y_pos, bars)
    plt.ylabel("Accuracy (%)")
    plt.title("Intrusion Detection Accuracy")
    plt.show()


font = ("times", 16, "bold")
title = Label(main, text="DETECTION OF NETWORK INTRUSION USING DCGAN:SEMI-SUPERVISED APPROACH")
title.config(bg="PaleGreen2", fg="Khaki4")
title.config(font=font)
title.config(height=3, width=120)
title.place(x=0, y=5)

font1 = ("times", 14, "bold")
uploadButton = Button(main, text="Upload NSL KDD Dataset", command=upload)
uploadButton.place(x=700, y=100)
uploadButton.config(font=font1)

pathlabel = Label(main)
pathlabel.config(bg="DarkOrange1", fg="white")
pathlabel.config(font=font1)
pathlabel.place(x=700, y=150)

preprocessButton = Button(main, text="Preprocess Dataset", command=preprocess)
preprocessButton.place(x=700, y=200)
preprocessButton.config(font=font1)

modelButton = Button(main, text="Generate Training Model", command=generateModel)
modelButton.place(x=700, y=250)
modelButton.config(font=font1)

runsvm = Button(main, text="Run SVM Algorithm", command=runSVM)
runsvm.place(x=700, y=300)
runsvm.config(font=font1)

annButton = Button(main, text="Run ANN Algorithm", command=runANN)
annButton.place(x=700, y=350)
annButton.config(font=font1)

attackButton = Button(main, text="Upload Test Data & Detect Attack", command=detectAttack)
attackButton.place(x=700, y=400)
attackButton.config(font=font1)

graphButton = Button(main, text="Accuracy Graph", command=graph)
graphButton.place(x=700, y=450)
graphButton.config(font=font1)

font1 = ("times", 12, "bold")
text = Text(main, height=30, width=80)
scroll = Scrollbar(text)
text.configure(yscrollcommand=scroll.set)
text.place(x=10, y=100)
text.config(font=font1)

main.config(bg="PeachPuff2")
main.mainloop()
