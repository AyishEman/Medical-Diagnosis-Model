# predictor_CLI.py
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
import joblib
import numpy as np
import pandas as pd

model=joblib.load("model/diagnosis_model.pkl")
symptom_coulmn=joblib.load("model/symptom_columns.pkl")
print("Loaded successfully")
print("Availible Symptoms:")
print(", ".join(symptom_coulmn))

user_input=input("Enter your symptoms here (comma-separated):")
user_symptoms=[sym.strip().lower().replace(" ","_") for sym in user_input.split(",")]

input_vector=[]
for symptom in symptom_coulmn:
    if symptom in user_symptoms:
        input_vector.append(1)
    else:
        input_vector.append(0)

input_vector=np.array(input_vector).reshape(1,-1)
predicted_disease=model.predict(input_vector)[0]
print("Predicted Disease:", predicted_disease)

# Loading the original dataset to get treatment info
df = pd.read_csv("data/symp_disease_med.csv")
df.dropna(inplace=True)
df["Disease"] = df["Disease"].str.lower()
df["Recommended_Medicine"] = df["Recommended_Medicine"].str.lower()

medicine=df[df["Disease"]==predicted_disease]["Recommended_Medicine"].unique()
if len(medicine) > 0:
    print("Suggested Medicines:")
    for med in medicine:
        print("-", med)
else:
    print("No medicine found for this disease.")
