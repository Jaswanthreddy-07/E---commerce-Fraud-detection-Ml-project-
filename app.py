from flask import Flask, request, render_template
import pickle
import pandas as pd

app = Flask(__name__)

# Load model and data
data = pickle.load(open('./model/raw_data.pkl', 'rb'))
model = pickle.load(open('./model/model.pkl', 'rb'))


@app.route('/', methods=['GET'])
def index():
    return render_template(
        'index.html',
        sources=sorted(data['source'].unique()),
        browsers=sorted(data['browser'].unique()),
        sexs=sorted(data['sex'].unique()),
        country_names=sorted(data['country_name'].unique()),
        signup_day_names=sorted(data['signup_day_name'].unique()),
        purchase_day_names=sorted(data['purchase_day_name'].unique())
    )


@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get inputs
        source = request.form['source']
        browser = request.form['browser']
        sex = request.form['sex']
        age = int(request.form['age'])
        country_name = request.form['country_name']
        n_device_occur = int(request.form['n_device_occur'])
        signup_month = int(request.form['signup_month'])
        signup_day = int(request.form['signup_day'])
        signup_day_name = request.form['signup_day_name']
        purchase_month = int(request.form['purchase_month'])
        purchase_day = int(request.form['purchase_day'])
        purchase_day_name = request.form['purchase_day_name']
        purchase_over_time = float(request.form['purchase_over_time'])

        # Validation
        if purchase_day > 31 or signup_day > 31:
            return "❌ Invalid day input (must be ≤ 31)"

        # Create DataFrame
        query = pd.DataFrame([{
            'source': source,
            'browser': browser,
            'sex': sex,
            'age': age,
            'country_name': country_name,
            'n_device_occur': n_device_occur,
            'signup_month': signup_month,
            'signup_day': signup_day,
            'signup_day_name': signup_day_name,
            'purchase_month': purchase_month,
            'purchase_day': purchase_day,
            'purchase_day_name': purchase_day_name,
            'purchase_over_time': purchase_over_time
        }])

        # Prediction
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(query)[0][1]
        else:
            proba = 0.0

        print("Fraud Probability:", proba)

        # Threshold
        if proba >= 0.3:
            prediction = "Illegal"
        else:
            prediction = "Legal"

        # Debug
        print("----------- DEBUG -----------")
        print("Input Data:\n", query)
        print("Prediction:", prediction)
        print("-----------------------------")

    except Exception as e:
        return f"❌ Error: {str(e)}"

    return render_template(
        'index.html',
        prediction=prediction,
        sources=sorted(data['source'].unique()),
        browsers=sorted(data['browser'].unique()),
        sexs=sorted(data['sex'].unique()),
        country_names=sorted(data['country_name'].unique()),
        signup_day_names=sorted(data['signup_day_name'].unique()),
        purchase_day_names=sorted(data['purchase_day_name'].unique())
    )


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
