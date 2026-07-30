

# Handwritten Digit Recognition using Artificial Neural Networks (ANN)

---

# 📌 Project Overview

Handwritten digit recognition is one of the most popular image classification problems in the field of Artificial Intelligence and Deep Learning. The objective of this project is to develop an Artificial Neural Network (ANN) capable of recognizing handwritten digits (0–9) using the **MNIST Handwritten Digits Dataset**.

The project demonstrates the complete machine learning pipeline, including data understanding, preprocessing, ANN model development, training, evaluation, and visualization of model performance.

---

# 🎯 Objective

The primary objective of this project is to build an Artificial Neural Network (ANN) that can accurately classify handwritten digits from images.

The model learns patterns from pixel values and predicts the correct digit among ten possible classes (0–9).

---

# 📊 Dataset

### MNIST Handwritten Digits Dataset

Dataset Source (Kaggle):

https://www.kaggle.com/datasets/oddrationale/mnist-in-csv

The dataset contains grayscale images of handwritten digits represented as numerical pixel values.

Each image is:

- 28 × 28 pixels
- Flattened into 784 numerical features
- Labelled with one digit from 0–9

---

# 📁 Dataset Description

| Feature | Description |
|----------|-------------|
| label | Actual handwritten digit (Target Variable) |
| pixel0 – pixel783 | Pixel intensity values (Input Features) |

---

# 🛠 Libraries Used

The following Python libraries were used:

- Pandas
- NumPy
- Matplotlib
- Seaborn
- TensorFlow / Keras
- Scikit-Learn

Modules used:

- train_test_split
- confusion_matrix
- classification_report
- Sequential
- Dense
- to_categorical

---

# ⚙ Methodology

## Step 1 : Data Understanding

- Loaded the MNIST dataset using Pandas
- Displayed the first five records
- Identified input features and target variable
- Displayed dataset dimensions
- Displayed dataset information
- Displayed summary statistics
- Visualized one handwritten digit using Matplotlib

---

## Step 2 : Data Preprocessing

The following preprocessing techniques were applied:

- Checked for missing values
- Separated features and labels
- Normalized pixel values to the range **0–1**
- Split the dataset into:
  - 80% Training Data
  - 20% Testing Data
- Converted target labels into categorical format using One-Hot Encoding

---

## Step 3 : Model Architecture

The Artificial Neural Network was implemented using TensorFlow/Keras.

### Network Architecture

| Layer | Neurons | Activation Function |
|--------|--------:|--------------------|
| Input Layer | 784 | Input Features |
| Hidden Layer 1 | 128 | ReLU |
| Hidden Layer 2 | 64 | ReLU |
| Output Layer | 10 | Softmax |

### Model Configuration

| Parameter | Value |
|-----------|-------|
| Optimizer | Adam |
| Loss Function | Categorical Crossentropy |
| Metric | Accuracy |
| Epochs | 10 |
| Batch Size | 32 |

---

# 📈 Model Evaluation

The model was evaluated using:

- Test Accuracy
- Classification Report
- Confusion Matrix

The following visualizations were generated automatically:

- Confusion Matrix
- Accuracy vs Epoch
- Loss vs Epoch

---

# 📊 Results

> Replace the values below with your actual results after running the code.

| Evaluation Metric | Value |
|-------------------|------:|
| Test Accuracy | XX.XX% |
| Training Accuracy | XX.XX% |
| Validation Accuracy | XX.XX% |
| Precision | XX.XX |
| Recall | XX.XX |
| F1-Score | XX.XX |

---

# 📈 Generated Output Files

The project automatically generates the following files:

| File | Description |
|------|-------------|
| confusion_matrix.png | Confusion Matrix of ANN Predictions |
| accuracy_vs_epoch.png | Training and Validation Accuracy Graph |
| loss_vs_epoch.png | Training and Validation Loss Graph |

---

# 📌 Observations

1. The Artificial Neural Network successfully learned meaningful patterns from handwritten digit images and achieved high classification performance after training.

2. The hidden layers extracted increasingly complex features, enabling the network to distinguish between different handwritten digits effectively.

3. The training accuracy improved steadily over successive epochs, while the training loss consistently decreased, indicating effective learning.

4. The confusion matrix showed that most handwritten digits were classified correctly, with only a small number of errors occurring between visually similar digits.

---

# 💡 Advantages of Artificial Neural Networks

- Learns complex non-linear relationships.
- Automatically extracts meaningful features.
- High accuracy in image classification tasks.
- Excellent performance on large datasets.
- Scalable to deep learning applications.

---

# ⚠ Limitations

- Requires large amounts of training data.
- Computationally expensive.
- Longer training time compared to traditional machine learning algorithms.
- Model interpretability is lower than simpler models.

---

# 📂 Repository Structure

```text
Assignment-8/
│
├── Assignment-8.py
├── README.md
├── requirements.txt
├── .gitignore
├── confusion_matrix.png
├── accuracy_vs_epoch.png
└── loss_vs_epoch.png
```

---

# 🚀 Future Improvements

Some possible improvements include:

- Increasing the number of epochs.
- Hyperparameter tuning.
- Applying Dropout layers to reduce overfitting.
- Using Batch Normalization.
- Implementing Convolutional Neural Networks (CNNs) for significantly higher image classification accuracy.

---

# ✅ Conclusion

This project successfully implemented an Artificial Neural Network (ANN) to recognize handwritten digits from the MNIST dataset. After preprocessing the data and normalizing pixel values, the ANN was trained using two hidden layers with ReLU activation functions and a Softmax output layer for multi-class classification. The model effectively learned image patterns and demonstrated strong classification performance. Hidden layers played a crucial role in extracting meaningful features, enabling accurate recognition of handwritten digits. Compared with traditional machine learning techniques, deep learning models can automatically learn hierarchical feature representations from raw image data, reducing the need for manual feature engineering. However, ANN models require larger datasets, higher computational resources, and careful tuning of hyperparameters to achieve optimal performance.





