# train_model.py
import pandas as pd
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Loading csv file
df=pd.read_csv("data/symp_disease_med.csv")
print("shape of dataset:",df.shape)

# Cleaning and preprocessing 
df.dropna(inplace=True) 
df["Disease"]=df["Disease"].str.lower()
df["Recommended_Medicine"]=df["Recommended_Medicine"].str.lower()
print(df.head())

# Defining Features and Target
X=df.drop(columns=["Disease","Recommended_Medicine"])
y=df["Disease"]
X_train,X_test,y_train,y_test=train_test_split(X,y,train_size=0.8,random_state=42)

# Model training
model=MultinomialNB()
model.fit(X_train,y_train)

# Testing
prediction=model.predict(X_test)
accuracy=accuracy_score(y_test,prediction)
print("Model's acuracy score:",round(accuracy*100,2),"%")

# Saving the trained model
import joblib
joblib.dump(model,"model/diagnosis_model.pkl")
joblib.dump(list(X.columns),"model/symptom_columns.pkl")
print("done")
