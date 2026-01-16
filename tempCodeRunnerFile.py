from flask import Flask, request, render_template, jsonify
import pickle
import pandas as pd

app = Flask(__name__)

# Load trained model
with open("heart_disease_model.pkl", "rb") as f:
    model = pickle.load(f)

# Load column order
with open("columns.pkl", "rb") as f:
    columns_order = pickle.load(f)

# Define which columns are categorical
categorical_cols = [
    "sex",
    "chest_pain_type",
    "fasting_blood_sugar",
    "rest_ecg",
    "exercise_induced_angina",
    "slope",
    "vessels_colored_by_flourosopy",
    "thalassemia"
]

# Mapping for categorical columns (same as cat.codes in train)
# We will use pandas.Categorical for consistency
def encode_input(df):
    for col in categorical_cols:
        df[col] = pd.Categorical(df[col]).codes
    return df

@app.route('/')
def home():
    return render_template("index.html")  # Your HTML form page

@app.route('/submit', methods=['POST'])
def submit():
    try:
        # Get JSON data from request
        data = request.form  # or request.get_json() if JSON
        input_dict = {}

        # Collect values for all columns
        for col in columns_order:
            if col not in data:
                return jsonify({"error": f"Missing input for {col}"}), 400
            input_dict[col] = [data[col]]  # as list for DataFrame

        # Convert to DataFrame
        input_df = pd.DataFrame(input_dict)

        # Encode categorical
        input_df = encode_input(input_df)

        # Make prediction
        prediction = model.predict(input_df)[0]

        # Map result
        result = "Heart Disease Present" if prediction == 1 else "No Heart Disease"

        return jsonify({"prediction": int(prediction), "result": result})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)
