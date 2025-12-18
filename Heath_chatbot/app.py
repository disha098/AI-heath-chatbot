import streamlit as st
import re
import random 
import pandas as pd
import numpy as np
import csv
from sklearn import preprocessing
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from difflib import get_close_matches
import warnings
warnings.filterwarnings("ignore")

# ------------------ PAGE CONFIG ------------------
st.set_page_config(
    page_title="MediBot AI",
    page_icon="🩺",
    layout="centered"
)

st.title("🩺 MediBot AI")
st.caption("AI-powered medical assistant")

st.warning(
    "⚠️ This chatbot is for informational purposes only and does not replace professional medical advice."
)

# ------------------ LOAD DATA ------------------
training = pd.read_csv(r"C:\Users\disha\Desktop\Projects\Heath_chatbot\dataset\Training.csv")
testing = pd.read_csv(r"C:\Users\disha\Desktop\Projects\Heath_chatbot\dataset\Testing.csv")

training.columns = training.columns.str.replace(r"\.\d+$", "", regex=True)
testing.columns = testing.columns.str.replace(r"\.\d+$", "", regex=True)
training = training.loc[:, ~training.columns.duplicated()]
testing = testing.loc[:, ~testing.columns.duplicated()]

cols = training.columns[:-1]
x = training[cols]
y = training["prognosis"]

le = preprocessing.LabelEncoder()
y = le.fit_transform(y)

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.33, random_state=42
)

model = RandomForestClassifier(n_estimators=300, random_state=42)
model.fit(x_train, y_train)

# ------------------ DICTIONARIES ------------------
severityDictionary = {}
description_list = {}
precautionDictionary = {}

symptoms_dict = {symptom: idx for idx, symptom in enumerate(x)}

def getDescription():
    with open(r"C:\Users\disha\Desktop\Projects\Heath_chatbot\masterdata\symptom_Description.csv") as f:
        for row in csv.reader(f):
            description_list[row[0]] = row[1]

def getSeverityDict():
    with open(r"C:\Users\disha\Desktop\Projects\Heath_chatbot\masterdata\Symptom_severity.csv") as f:
        for row in csv.reader(f):
            try:
                severityDictionary[row[0]] = int(row[1])
            except:
                pass

def getprecautionDict():
    with open(r"C:\Users\disha\Desktop\Projects\Heath_chatbot\masterdata\symptom_precaution.csv") as f:
        for row in csv.reader(f):
            precautionDictionary[row[0]] = [row[1], row[2], row[3], row[4]]

getDescription()
getSeverityDict()
getprecautionDict()

# ------------------ SYMPTOM EXTRACTION ------------------
symptom_synonyms = {
    "stomach ache": "stomach_pain",
    "belly pain": "stomach_pain",
    "tummy pain": "stomach_pain",
    "loose motions": "diarrhea",
    "high temperature": "fever",
    "temperature": "fever",
    "feaver": "fever",
    "coughing": "cough",
    "throat pain": "sore_throat",
    "cold": "chills",
    "breathing issue": "breathlessness",
    "shortness of breath": "breathlessness",
    "body ache": "muscle_pain",
}

def extract_symptoms(user_input, all_symptoms):
    extracted = []
    text = user_input.lower().replace("-", " ")

    for phrase, mapped in symptom_synonyms.items():
        if phrase in text:
            extracted.append(mapped)

    for symptom in all_symptoms:
        if symptom.replace("_", " ") in text:
            extracted.append(symptom)

    words = re.findall(r"\w+", text)
    for word in words:
        close = get_close_matches(
            word, [s.replace("_", " ") for s in all_symptoms], n=1, cutoff=0.8
        )
        if close:
            for sym in all_symptoms:
                if sym.replace("_", " ") == close[0]:
                    extracted.append(sym)

    return list(set(extracted))

# ------------------ PREDICTION ------------------
def predict_disease(symptoms_list):
    input_vector = np.zeros(len(symptoms_dict))
    for symptom in symptoms_list:
        input_vector[symptoms_dict[symptom]] = 1

    proba = model.predict_proba([input_vector])[0]
    pred = np.argmax(proba)

    disease = le.inverse_transform([pred])[0]
    confidence = round(proba[pred] * 100, 2)

    return disease, confidence

# ------------------ USER INPUT UI ------------------
st.subheader("🧍 Patient Details")

name = st.text_input("Name")
age = st.number_input("Age", min_value=1, max_value=120)
gender = st.selectbox("Gender", ["Male", "Female", "Other"])

symptom_text = st.text_area(
    "Describe your symptoms",
    placeholder="e.g. I have fever and stomach pain"
)

days = st.number_input("Days experiencing symptoms", min_value=1, max_value=365)
severity = st.slider("How severe do you feel? (1–10)", 1, 10)

pre_exist = st.text_input("Pre-existing conditions (if any)")
lifestyle = st.text_input("Lifestyle (smoking, alcohol, sleep issues)")
family = st.text_input("Family history (if any)")

# ------------------ DIAGNOSIS BUTTON ------------------
if st.button("🔍 Analyze Condition"):

    symptoms_list = extract_symptoms(symptom_text, cols)

    if not symptoms_list:
        st.error("❌ No symptoms detected. Please describe clearly.")
    else:
        st.success(f"Detected symptoms: {', '.join(symptoms_list)}")

        disease, confidence = predict_disease(symptoms_list)

        st.subheader("🩺 Diagnosis Result")
        st.write(f"**Possible Disease:** {disease}")
        st.write(f"**Confidence:** {confidence}%")

        st.info(description_list.get(disease, "No description available."))

        if disease in precautionDictionary:
            st.subheader("🛡️ Precautions")
            for i, prec in enumerate(precautionDictionary[disease], 1):
                st.write(f"{i}. {prec}")

        st.success(f"Stay healthy, {name}! 🌿")