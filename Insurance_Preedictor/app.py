from flask import Flask, render_template, request
import pandas as pd
import pickle
import numpy as np

app = Flask(__name__)

model = pickle.load(open('insurance_model.pkl', 'rb'))
encoder = pickle.load(open('encoder.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():

    age = int(request.form['age'])
    bmi = float(request.form['bmi'])
    children = int(request.form['children'])
    sex = request.form['sex']
    smoker = request.form['smoker']
    region = request.form['region']

    cat_df = pd.DataFrame({
        'sex':[sex],
        'smoker':[smoker],
        'region':[region]
    })

    encoded = encoder.transform(cat_df)

    final_input = np.hstack((
        [[age,bmi,children]],
        encoded
    ))

    prediction = model.predict(final_input)[0]

    return render_template(
        'index.html',
        prediction_text=f'Estimated Insurance Charge: ₹ {prediction:.2f}'
    )

if __name__ == '__main__':
    app.run(debug=True)