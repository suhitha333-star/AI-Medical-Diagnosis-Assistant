from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import pickle
import os

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load dataset
df = pd.read_csv(os.path.join(BASE_DIR, "Training.csv"))

# Load additional datasets
description_df = pd.read_csv(os.path.join(BASE_DIR, "description.csv"))
precautions_df = pd.read_csv(os.path.join(BASE_DIR, "precautions.csv"))
medications_df = pd.read_csv(os.path.join(BASE_DIR, "medications.csv"))
diets_df = pd.read_csv(os.path.join(BASE_DIR, "diets.csv"))

# Load model
with open(os.path.join(BASE_DIR, "model.pkl"), "rb") as f:
    model = pickle.load(f)

# Load label encoder
with open(os.path.join(BASE_DIR, "label_encoder.pkl"), "rb") as f:
    label_encoder = pickle.load(f)

symptom_columns = list(df.drop("prognosis", axis=1).columns)


@app.route("/", methods=["GET", "POST"])
def home():

    prediction = ""
    description = ""
    medicine = ""
    diet = ""
    precautions = []

    if request.method == "POST":

        symptoms = request.form["symptoms"].lower().split(",")

        input_data = np.zeros(len(symptom_columns))

        for symptom in symptoms:
            symptom = symptom.strip()
            if symptom in symptom_columns:
                input_data[symptom_columns.index(symptom)] = 1

        pred = model.predict([input_data])
        prediction = label_encoder.inverse_transform(pred)[0]

        # Description
        desc = description_df[description_df["Disease"] == prediction]
        if not desc.empty:
            description = desc.iloc[0]["Description"]

        # Medication
        med = medications_df[medications_df["Disease"] == prediction]
        if not med.empty:
            medicine = med.iloc[0]["Medication"]

        # Diet
        diet_row = diets_df[diets_df["Disease"] == prediction]
        if not diet_row.empty:
            diet = diet_row.iloc[0]["Diet"]

        # Precautions
        precaution_row = precautions_df[precautions_df["Disease"] == prediction]

        if not precaution_row.empty:
            precautions = [
                precaution_row.iloc[0]["Precaution_1"],
                precaution_row.iloc[0]["Precaution_2"],
                precaution_row.iloc[0]["Precaution_3"],
                precaution_row.iloc[0]["Precaution_4"]
            ]

    return render_template(
        "index.html",
        prediction=prediction,
        description=description,
        medicine=medicine,
        diet=diet,
        precautions=precautions
    )


if __name__ == "__main__":
    app.run(debug=True)