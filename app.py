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

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/submit', methods=['POST'])
def submit():
    try:
        data = request.get_json()

        input_dict = {}
        for col in columns_order:
            input_dict[col] = [data[col]]

        input_df = pd.DataFrame(input_dict)

        prediction = model.predict(input_df)[0]

        result = "❤️ Heart Disease Present" if prediction == 1 else "✅ No Heart Disease"

        return jsonify({"result": result})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)
