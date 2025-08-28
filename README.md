# Medical Diagnosis Model

A machine learning project for training and using a **medical diagnosis model** based on symptoms.  
The model is trained using **Naive Bayes (MultinomialNB)** and can predict diseases from given symptoms, along with recommended medicines.

---

## Project Structure

```bash
Medical-Diagnosis-Model/
├── data/
│   └── symp_disease_med.csv      # Dataset (symptoms, diseases, medicines)
│
├── model/
│   ├── diagnosis_model.pkl       # Trained Naive Bayes model
│   └── symptom_columns.pkl       # List of feature (symptom) columns
│
├── train_model.py                # Script for training the model
├── predictor_CLI.py              # Command-line predictor for diseases
├── predictor_GUI.py              # Graphical User Interface for diagnosis
├── requirements.txt              # Dependencies
├── LICENSE                       # MIT License
└── README.md                     # Project documentation
```

---

## Requirements

Install dependencies using:
```bash
pip install -r requirements.txt
```
`requirements.txt` includes:
- numpy
- pandas
- scikit-learn
- joblib
- PyQt5

## Training the Model

Run the training script:
```bash
python train_model.py
```
This will:
- Load and preprocess the dataset (data/symp_disease_med.csv)
- Train a Multinomial Naive Bayes model
- Evaluate it with accuracy score
- Save the trained model in the:
    - model/diagnosis_model.pkl → trained model
    - model/symptom_columns.pkl → list of input features

## Using the Predictor (CLI)

Once trained, run the CLI predictor:
```bash
python predictor_CLI.py
```
It will:
- Load the trained model from:
    - model/diagnosis_model.pkl
    - model/symptom_columns.pkl
- Display available symptoms
- Ask for symptoms (comma-separated input)
- Predict the disease
- Suggest recommended medicines from the dataset

## Using the Predictor (GUI)

This project also provides a GUI to interact with the disease diagnosis model.

Run the GUI predictor:
```bash
python predictor_GUI.py
```
### Features

- Select multiple symptoms from a searchable list
- Get predicted disease instantly
- View recommended medicines for the disease

## License

This project is licensed under the MIT License – see the LICENSE file for details.

## Author

**Ayish Eman**
Project: Medical Diagnosis Model
