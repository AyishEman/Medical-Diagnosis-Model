# predictor_GUI.py
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
import sys
import joblib
import numpy as np
import pandas as pd
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QLabel, QLineEdit, QPushButton, 
                             QListWidget, QTextEdit, QComboBox, QCheckBox, 
                             QScrollArea, QGroupBox, QMessageBox, QFrame)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont, QPalette, QColor

class DiseaseDiagnosisApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.model = joblib.load("model/diagnosis_model.pkl")
        self.symptom_columns = joblib.load("model/symptom_columns.pkl")
        self.df = pd.read_csv("data/symp_disease_med.csv")
        self.df.dropna(inplace=True)
        self.df["Disease"] = self.df["Disease"].str.lower()
        self.df["Recommended_Medicine"] = self.df["Recommended_Medicine"].str.lower()
        
        self.initUI()
        
    def initUI(self):
        self.setWindowTitle('Disease Diagnosis System')
        self.setGeometry(100, 100, 900, 700)
        
        # Central widget and main layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        
        # Left panel for symptoms
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_panel.setMaximumWidth(350)
        
        # Available symptoms section
        symptoms_group = QGroupBox("Available Symptoms")
        symptoms_layout = QVBoxLayout(symptoms_group)
        
        self.symptoms_list = QListWidget()
        self.symptoms_list.addItems([symptom.replace('_', ' ').title() for symptom in self.symptom_columns])
        self.symptoms_list.setSelectionMode(QListWidget.MultiSelection)
        symptoms_layout.addWidget(self.symptoms_list)
        
        # Search box for symptoms
        search_layout = QHBoxLayout()
        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("Search symptoms...")
        self.search_input.textChanged.connect(self.filter_symptoms)
        search_layout.addWidget(self.search_input)
        
        symptoms_layout.addLayout(search_layout)
        left_layout.addWidget(symptoms_group)
        
        # Selected symptoms section
        selected_group = QGroupBox("Selected Symptoms")
        selected_layout = QVBoxLayout(selected_group)
        
        self.selected_list = QListWidget()
        selected_layout.addWidget(self.selected_list)
        
        # Buttons to manage selections
        button_layout = QHBoxLayout()
        self.add_button = QPushButton("Add Selected")
        self.add_button.clicked.connect(self.add_selected_symptoms)
        self.clear_button = QPushButton("Clear All")
        self.clear_button.clicked.connect(self.clear_selected_symptoms)
        
        button_layout.addWidget(self.add_button)
        button_layout.addWidget(self.clear_button)
        selected_layout.addLayout(button_layout)
        
        left_layout.addWidget(selected_group)
        
        # Right panel for results
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        
        # Diagnosis button
        self.diagnose_button = QPushButton("Diagnose Disease")
        self.diagnose_button.clicked.connect(self.diagnose)
        self.diagnose_button.setStyleSheet("QPushButton { background-color: #4CAF50; color: white; font-size: 16px; padding: 10px; }")
        right_layout.addWidget(self.diagnose_button)
        
        # Results section
        results_group = QGroupBox("Diagnosis Results")
        results_layout = QVBoxLayout(results_group)
        
        # Predicted disease box
        disease_group = QGroupBox("Predicted Disease")
        disease_layout = QVBoxLayout(disease_group)
        self.disease_text = QLabel("No diagnosis yet")
        self.disease_text.setStyleSheet("""
            QLabel { 
                font-weight: bold; 
                color: #2E86AB; 
                font-size: 18px; 
                padding: 20px; 
                background-color: #f0f8ff;
                border: 2px solid #2E86AB;
                border-radius: 5px;
            }
        """)
        self.disease_text.setAlignment(Qt.AlignCenter)
        self.disease_text.setMinimumHeight(80)
        disease_layout.addWidget(self.disease_text)
        results_layout.addWidget(disease_group)
        
        # Recommended medicines section
        medicine_group = QGroupBox("Recommended Medicines")
        medicine_layout = QVBoxLayout(medicine_group)
        self.medicine_text = QLabel("No medicine recommendations yet")
        self.medicine_text.setStyleSheet("""
            QLabel { 
                font-weight: bold; 
                color: #2E86AB; 
                font-size: 16px; 
                padding: 20px; 
                background-color: #f0f8ff;
                border: 2px solid #2E86AB;
                border-radius: 5px;
            }
        """)
        self.medicine_text.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.medicine_text.setWordWrap(True)
        self.medicine_text.setMinimumHeight(80)
        medicine_layout.addWidget(self.medicine_text)
        results_layout.addWidget(medicine_group)
        
        right_layout.addWidget(results_group)
        
        # Adding panels to main layout
        main_layout.addWidget(left_panel)
        main_layout.addWidget(right_panel)
        
        # Applying some styling
        self.apply_styling()
        
    def apply_styling(self):
        self.setStyleSheet("""
            QMainWindow {
                background-color: #f5f5f5;
            }
            QGroupBox {
                font-weight: bold;
                border: 2px solid #cccccc;
                border-radius: 5px;
                margin-top: 1ex;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px 0 5px;
            }
            QListWidget {
                border: 1px solid #cccccc;
                border-radius: 3px;
                background-color: white;
            }
        """)
        
    def filter_symptoms(self):
        search_text = self.search_input.text().lower()
        self.symptoms_list.clear()
        
        if not search_text:
            self.symptoms_list.addItems([symptom.replace('_', ' ').title() for symptom in self.symptom_columns])
            return
            
        filtered_symptoms = [symptom.replace('_', ' ').title() for symptom in self.symptom_columns 
                            if search_text in symptom.lower()]
        self.symptoms_list.addItems(filtered_symptoms)
        
    def add_selected_symptoms(self):
        selected_items = self.symptoms_list.selectedItems()
        for item in selected_items:
            # Checking if already in the list
            existing_items = [self.selected_list.item(i).text() for i in range(self.selected_list.count())]
            if item.text() not in existing_items:
                self.selected_list.addItem(item.text())
                
    def clear_selected_symptoms(self):
        self.selected_list.clear()
        
    def diagnose(self):
        if self.selected_list.count() == 0:
            QMessageBox.warning(self, "No Symptoms", "Please select at least one symptom.")
            return
            
        # To get selected symptoms and convert to model format
        selected_symptoms = [self.selected_list.item(i).text().lower().replace(" ", "_") 
                            for i in range(self.selected_list.count())]
        
        # To create input vector
        input_vector = []
        for symptom in self.symptom_columns:
            if symptom in selected_symptoms:
                input_vector.append(1)
            else:
                input_vector.append(0)
                
        input_vector = np.array(input_vector).reshape(1, -1)
        
        # Predicting disease
        predicted_disease = self.model.predict(input_vector)[0]
        
        # Displaying results
        self.disease_text.setText(predicted_disease.title())
        
        # Getting recommended medicines
        medicine = self.df[self.df["Disease"] == predicted_disease]["Recommended_Medicine"].unique()
        
        if len(medicine) > 0:
            medicine_text = "\n".join([f"• {med.title()}" for med in medicine])
            self.medicine_text.setText(medicine_text)
        else:
            self.medicine_text.setText("No medicine recommendations found for this disease.")
            
def main():
    app = QApplication(sys.argv)
    
    # Application style
    app.setStyle('Fusion')
    
    window = DiseaseDiagnosisApp()
    window.show()
    
    sys.exit(app.exec_())

if __name__ == '__main__':
    main()
    