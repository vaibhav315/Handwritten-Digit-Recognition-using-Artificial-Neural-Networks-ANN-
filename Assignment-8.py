# ==========================================================
# AI-ML Assignment 8
# Handwritten Digit Recognition using ANN
# ==========================================================

# ----------------------------------------------------------
# Import Libraries
# ----------------------------------------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import to_categorical

# ----------------------------------------------------------
# Task 1 : Data Understanding
# ----------------------------------------------------------

print("="*60)
print("LOADING DATASET")
print("="*60)

# Load MNIST Dataset
df = pd.read_csv("mnist_train.csv")

print("\n")

print("="*60)
print("FIRST FIVE RECORDS")
print("="*60)

print(df.head())

print("\n")

# ----------------------------------------------------------
# Input Features and Target Variable
# ----------------------------------------------------------

target_variable = "label"

input_features = df.columns[1:]

print("="*60)
print("TARGET VARIABLE")
print("="*60)

print(target_variable)

print("\n")

print("="*60)
print("NUMBER OF INPUT FEATURES")
print("="*60)

print(len(input_features))

print("\n")

# ----------------------------------------------------------
# Dataset Dimensions
# ----------------------------------------------------------

print("="*60)
print("DATASET SHAPE")
print("="*60)

print(df.shape)

print("\n")

# ----------------------------------------------------------
# Dataset Information
# ----------------------------------------------------------

print("="*60)
print("DATASET INFORMATION")
print("="*60)

print(df.info())

print("\n")

# ----------------------------------------------------------
# Summary Statistics
# ----------------------------------------------------------

print("="*60)
print("SUMMARY STATISTICS")
print("="*60)

print(df.describe())

print("\n")

# ----------------------------------------------------------
# Display Sample Digit
# ----------------------------------------------------------

print("="*60)
print("DISPLAYING SAMPLE DIGIT")
print("="*60)

sample_image = df.iloc[0,1:].values.reshape(28,28)

sample_label = df.iloc[0,0]

plt.figure(figsize=(4,4))

plt.imshow(sample_image,cmap="gray")

plt.title(f"Sample Digit : {sample_label}")

plt.axis("off")

plt.tight_layout()

plt.show()

# ==========================================================
# Task 2 : Data Preprocessing
# ==========================================================

print("="*60)
print("CHECKING MISSING VALUES")
print("="*60)

print(df.isnull().sum())

print("\n")

# ----------------------------------------------------------
# Separate Features and Target
# ----------------------------------------------------------

X = df.drop("label",axis=1)

y = df["label"]

print("="*60)
print("FEATURE MATRIX")
print("="*60)

print(X.shape)

print("\n")

print("="*60)
print("TARGET VECTOR")
print("="*60)

print(y.shape)

print("\n")

# ----------------------------------------------------------
# Normalize Pixel Values
# ----------------------------------------------------------

X = X / 255.0

print("="*60)
print("PIXEL VALUES NORMALIZED")
print("="*60)

print("Minimum Pixel Value :",X.min().min())

print("Maximum Pixel Value :",X.max().max())

print("\n")

# ----------------------------------------------------------
# Train Test Split
# ----------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.20,

    random_state=42,

    stratify=y

)

print("="*60)
print("TRAIN TEST SPLIT")
print("="*60)

print("Training Samples :",X_train.shape[0])

print("Testing Samples :",X_test.shape[0])

print("\n")

# ----------------------------------------------------------
# One Hot Encoding
# ----------------------------------------------------------

y_train = to_categorical(y_train)

y_test = to_categorical(y_test)

print("="*60)
print("ONE HOT ENCODING COMPLETED")
print("="*60)

print("Training Labels Shape :",y_train.shape)

print("Testing Labels Shape :",y_test.shape)

print("\n")

# ==========================================================
# Task 3
# Model Development
# ==========================================================

print("="*60)
print("BUILDING ARTIFICIAL NEURAL NETWORK")
print("="*60)
# ----------------------------------------------------------
# Build ANN Model
# ----------------------------------------------------------

model = Sequential()

# Input Layer + Hidden Layer 1
model.add(Dense(
    128,
    activation="relu",
    input_shape=(784,)
))

# Hidden Layer 2
model.add(Dense(
    64,
    activation="relu"
))

# Output Layer
model.add(Dense(
    10,
    activation="softmax"
))

print(model.summary())

# ----------------------------------------------------------
# Compile Model
# ----------------------------------------------------------

model.compile(

    optimizer="adam",

    loss="categorical_crossentropy",

    metrics=["accuracy"]

)

print("\nModel Compiled Successfully")

# ----------------------------------------------------------
# Train Model
# ----------------------------------------------------------

print("\n")
print("="*60)
print("TRAINING MODEL")
print("="*60)

history = model.fit(

    X_train,

    y_train,

    validation_split=0.2,

    epochs=10,

    batch_size=32,

    verbose=1

)

# ----------------------------------------------------------
# Predict Test Data
# ----------------------------------------------------------

predictions = model.predict(X_test)

y_pred = np.argmax(predictions, axis=1)

y_true = np.argmax(y_test, axis=1)

# ==========================================================
# Task 4 : Model Evaluation
# ==========================================================

print("\n")
print("="*60)
print("MODEL EVALUATION")
print("="*60)

test_loss, test_accuracy = model.evaluate(

    X_test,

    y_test,

    verbose=0

)

print(f"Test Accuracy : {test_accuracy:.4f}")

print(f"Test Loss     : {test_loss:.4f}")

print("\n")

# ----------------------------------------------------------
# Classification Report
# ----------------------------------------------------------

print("="*60)
print("CLASSIFICATION REPORT")
print("="*60)

print(

    classification_report(

        y_true,

        y_pred

    )

)

# ----------------------------------------------------------
# Confusion Matrix
# ----------------------------------------------------------

cm = confusion_matrix(

    y_true,

    y_pred

)

plt.figure(figsize=(10,8))

sns.heatmap(

    cm,

    annot=True,

    fmt="d",

    cmap="Blues"

)

plt.xlabel("Predicted Label")

plt.ylabel("True Label")

plt.title("Confusion Matrix")

plt.tight_layout()

plt.savefig("confusion_matrix.png")

plt.show()

# ----------------------------------------------------------
# Accuracy vs Epoch
# ----------------------------------------------------------

plt.figure(figsize=(8,5))

plt.plot(

    history.history["accuracy"],

    label="Training Accuracy"

)

plt.plot(

    history.history["val_accuracy"],

    label="Validation Accuracy"

)

plt.title("Accuracy vs Epoch")

plt.xlabel("Epoch")

plt.ylabel("Accuracy")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig("accuracy_vs_epoch.png")

plt.show()

# ----------------------------------------------------------
# Loss vs Epoch
# ----------------------------------------------------------

plt.figure(figsize=(8,5))

plt.plot(

    history.history["loss"],

    label="Training Loss"

)

plt.plot(

    history.history["val_loss"],

    label="Validation Loss"

)

plt.title("Loss vs Epoch")

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig("loss_vs_epoch.png")

plt.show()

# ==========================================================
# Observations
# ==========================================================

print("\n")
print("="*60)
print("OBSERVATIONS")
print("="*60)

print("1. The ANN achieved high classification accuracy on the MNIST handwritten digit dataset after 10 training epochs.")

print("2. Hidden layers with ReLU activation successfully learned complex patterns from handwritten digit images.")

print("3. The Accuracy vs Epoch graph shows steady improvement during training while the Loss vs Epoch graph demonstrates a consistent decrease in error.")

print("4. The confusion matrix indicates that most digits are classified correctly, with only a few misclassifications occurring between visually similar digits.")

# ==========================================================
# Conclusion
# ==========================================================

print("\n")
print("="*60)
print("CONCLUSION")
print("="*60)

conclusion = """
This project implemented an Artificial Neural Network (ANN) using TensorFlow/Keras to classify handwritten digits from the MNIST dataset. The network consisted of two hidden layers with ReLU activation functions and a Softmax output layer for multi-class classification. The model achieved high accuracy after training for ten epochs, demonstrating the effectiveness of neural networks in image classification tasks. Hidden layers played an important role by learning increasingly complex features from the input images, enabling accurate recognition of handwritten digits. Compared to many traditional machine learning algorithms, deep learning can automatically learn feature representations directly from raw data without manual feature engineering. However, ANN models generally require large datasets, greater computational resources, and longer training times than simpler machine learning techniques.
"""

print(conclusion)

print("\n")
print("="*60)
print("ASSIGNMENT COMPLETED SUCCESSFULLY")
print("="*60)
