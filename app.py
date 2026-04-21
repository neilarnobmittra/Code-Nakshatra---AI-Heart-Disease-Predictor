from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)
CORS(app)

print("Loading heart.csv and training models...")
df = pd.read_csv('heart.csv')

X = df.drop('target', axis=1)
y = df['target']

# One-hot encoding
X = pd.get_dummies(X, columns=['cp', 'thal'], drop_first=True)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

lr = LogisticRegression(max_iter=1000)
lr.fit(X_scaled, y)

rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X, y)

print("✅ Models trained successfully!")

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json['features']
    model_type = request.json.get('model', 0)

    # Convert to DataFrame
    input_df = pd.DataFrame([data])

    # Safely apply get_dummies only for columns that exist
    for col in ['cp', 'thal']:
        if col in input_df.columns:
            input_df = pd.get_dummies(input_df, columns=[col], drop_first=True)

    # Add missing columns with 0
    for col in X.columns:
        if col not in input_df.columns:
            input_df[col] = 0

    input_df = input_df[X.columns]

    if model_type == 0:   # Logistic Regression
        prob = lr.predict_proba(scaler.transform(input_df))[0][1]
    else:                 # Random Forest
        prob = rf.predict_proba(input_df)[0][1]

    prob_percent = round(prob * 100, 1)

    # Risk logic
    if prob > 0.65:
        risk = "HIGH RISK"
        icon = "🔴"
        precautions = "<li>Consult cardiologist immediately</li><li>Start prescribed medicines</li><li>Strict low salt & low fat diet</li>"
    elif prob > 0.35:
        risk = "MODERATE RISK"
        icon = "🟡"
        precautions = "<li>Visit doctor within 1 week</li><li>Daily 30-45 min exercise</li><li>Control BP & Cholesterol</li>"
    else:
        risk = "LOW RISK"
        icon = "🟢"
        precautions = "<li>Continue healthy lifestyle</li><li>Regular exercise & balanced diet</li>"

    return jsonify({
        "probability": prob_percent,
        "risk": risk,
        "subtitle": "Heart disease " + ("likely" if prob > 0.5 else "unlikely"),
        "risk_icon": icon,
        "precautions": precautions
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)
