# Human Sitting Posture Classification Using Machine Learning

A supervised machine learning project that identifies five types of human sitting postures using 3D body pose coordinates.

## Overview

Can a machine learning model recognise how a person is sitting using body landmark coordinates?

This project explores that question using the **MultiPosture dataset**. It uses 3D coordinates from 33 body landmarks to classify five upper-body sitting postures.

The project covers data exploration, feature preparation, model training, evaluation, feature importance analysis, and an interactive Streamlit application.

## Postures Classified

The model predicts one of five upper-body postures:

| Label | Posture |
|:---:|---|
| TUP | Trunk Upright |
| TLF | Trunk Leaning Forward |
| TLB | Trunk Leaning Backward |
| TLL | Trunk Leaning Left |
| TLR | Trunk Leaning Right |

## Dataset

**Dataset:** [MultiPosture Dataset – Zenodo](https://zenodo.org/records/14230872)

| Dataset Detail | Information |
|---|---:|
| Total samples | 4,794 |
| Participants | 13 |
| Body landmarks | 33 |
| Coordinate features | 99 |
| Coordinate dimensions | X, Y, Z |
| Target classes | 5 |

The `upperbody_label` column is used as the prediction target. The participant ID (`subject`) is used for group-based evaluation and is excluded from the model features.

**Note:** The dataset is not included in this repository. Download `data.csv` from the source above and place it in the project root directory to run the notebook.

## Project Workflow

1. **Data Exploration:** Examined the dataset, posture distribution, participant representation, and coordinate features.
2. **Data Preparation:** Separated the 99 numerical coordinate features from the target labels.
3. **Model Training:** Built and compared Decision Tree and Random Forest classifiers.
4. **Model Evaluation:** Used Stratified Group 5-Fold Cross-Validation to evaluate performance on participants not seen during training in each fold.
5. **Feature Importance:** Identified body landmarks contributing most to the Random Forest predictions.
6. **Deployment:** Developed an interactive Streamlit application for posture classification.

## Model Performance

Two supervised machine learning algorithms were compared.

| Evaluation Metric | Decision Tree | Random Forest |
|---|---:|---:|
| Accuracy | 96.2% | **96.4%** |
| Balanced Accuracy | 94.1% | **95.5%** |
| Macro F1-Score | 95.1% | **95.8%** |

*Results represent average test scores across five participant-based cross-validation folds.*

### Unseen Participant Evaluation

An additional evaluation was performed by training the model on 10 participants and testing it on 3 completely held-out participants.

| Evaluation Detail | Result |
|---|---:|
| Training participants | 10 |
| Unseen testing participants | 3 |
| Test samples | 1,164 |
| Accuracy | **98.28%** |
| Balanced Accuracy | **97.25%** |

This evaluation provides an additional measure of performance on participants not included in training. It uses the same dataset and is not an independent external dataset evaluation.

## Project Visuals

### 1. Confusion Matrix

The confusion matrix shows how correctly the Random Forest model classified each posture and where misclassifications occurred.

![Random Forest Confusion Matrix](outputs/confusion_matrix.png)

### 2. Feature Importance

This chart displays the 15 body landmarks with the highest combined feature importance scores in the final Random Forest model.

![Top 15 Important Body Landmarks](outputs/feature_importance.png)

## Application Output

An interactive application was developed using Streamlit to demonstrate the trained model.

Users can upload a CSV file containing the required 99 pose-coordinate features and view the model's predictions.

### Streamlit Application

![Streamlit Application Output](outputs/streamlit_app.png)

### Application Features

- Upload pose-coordinate CSV files.
- Predict sitting posture for each sample.
- View prediction confidence scores.
- Explore prediction summaries.
- Download prediction results as a CSV file.

**Note:** The application currently works with pre-extracted 3D pose coordinates. It does not directly process images, videos, or webcam input. Confidence scores are model estimates, not guarantees of prediction correctness.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Analysis | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Model Serialization | Joblib |
| Application Development | Streamlit |
| Development Tools | Jupyter Notebook, VS Code |

## Project Structure

```text
Human_posture_classification/
│
├── app/
│   └── app.py
│
├── models/
│   └── posture_classifier.joblib
│
├── outputs/
│   ├── confusion_matrix.png
│   ├── feature_importance.png
│   └── streamlit_app.png
│
├── Human_Posture_Classification.ipynb
├── requirements.txt
├── .gitignore
└── README.md
```

The dataset, backup notebook, and temporary evaluation files are excluded from the repository.

## Run the Project Locally

### Step 1: Clone the repository

```bash
git clone https://github.com/imsabakhan/Human-Sitting-Posture-Classification.git
```

### Step 2: Navigate to the project directory

```bash
cd Human-Sitting-Posture-Classification
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Download the dataset

Download `data.csv` from the [MultiPosture dataset on Zenodo](https://zenodo.org/records/14230872) and place it in the project root directory if you want to run the notebook.

### Step 5: Launch the application

```bash
streamlit run app/app.py
```

Open the local URL displayed in your terminal to interact with the application.

## Limitations and Future Improvements

- The model has been evaluated using participants from a single dataset.
- Prediction quality depends on the quality and format of the input pose coordinates.
- The current application requires pre-extracted 3D pose coordinates.
- Future improvements could include image/video-based pose extraction and evaluation on additional datasets.

## Author

**Saba Khan**

- [GitHub](https://github.com/imsabakhan)
- [LinkedIn](https://linkedin.com/in/saba-khan-aaa8273aa/)

---

*Built as a hands-on project to explore supervised machine learning, human pose data, and model deployment.*