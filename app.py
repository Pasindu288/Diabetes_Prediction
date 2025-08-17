import streamlit as st
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# =======================
# Load and preprocess dataset
# =======================
@st.cache_resource
def load_data_and_train():
    df = pd.read_csv("diabetes_prediction_dataset_no_outliers.csv")

    # Encode categorical variables
    le_gender = LabelEncoder()
    df['gender'] = le_gender.fit_transform(df['gender'])

    le_smoking = LabelEncoder()
    df['smoking_history'] = le_smoking.fit_transform(df['smoking_history'])

    # Scale numerical columns
    numerical_columns = ['age', 'bmi', 'HbA1c_level', 'blood_glucose_level']
    scaler = StandardScaler()
    df[numerical_columns] = scaler.fit_transform(df[numerical_columns])

    # Features and target
    X = df.drop("diabetes", axis=1)
    y = df["diabetes"]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train Random Forest
    rf_classifier = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_classifier.fit(X_train, y_train)

    return rf_classifier, le_gender, le_smoking, scaler, numerical_columns, X_test, y_test


# Load model and preprocessors
model, le_gender, le_smoking, scaler, numerical_columns, X_test, y_test = load_data_and_train()


# =======================
# Streamlit UI
# =======================
st.title("🩺 Diabetes Prediction App")
st.write("Enter patient details to predict the risk of diabetes using a Random Forest model.")

# Collect input from user
gender = st.selectbox("Gender", le_gender.classes_)
age = st.number_input("Age", min_value=0, max_value=120, value=30)
hypertension = st.selectbox("Hypertension", [0, 1])
heart_disease = st.selectbox("Heart Disease", [0, 1])
smoking_history = st.selectbox("Smoking History", le_smoking.classes_)
bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=25.0)
hba1c = st.number_input("HbA1c Level", min_value=3.0, max_value=15.0, value=5.5)
glucose = st.number_input("Blood Glucose Level", min_value=50, max_value=300, value=120)

# Button to predict
if st.button("Predict Diabetes Risk"):
    # Prepare input
    input_data = {
        "gender": le_gender.transform([gender])[0],
        "age": age,
        "hypertension": hypertension,
        "heart_disease": heart_disease,
        "smoking_history": le_smoking.transform([smoking_history])[0],
        "bmi": bmi,
        "HbA1c_level": hba1c,
        "blood_glucose_level": glucose,
    }

    input_df = pd.DataFrame([input_data])

    # Scale numerical values
    input_df[numerical_columns] = scaler.transform(input_df[numerical_columns])

    # Predict
    prediction = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0]

    st.subheader("🔍 Prediction Result:")
    if prediction == 1:
        st.error(f"⚠️ High risk of Diabetes (Probability: {prob[1]:.2f})")
    else:
        st.success(f"✅ Low risk of Diabetes (Probability: {prob[0]:.2f})")

# Model performance on test data
if st.checkbox("Show Model Performance on Test Data"):
    from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

    y_pred = model.predict(X_test)
    st.write(f"**Accuracy:** {accuracy_score(y_test, y_pred):.4f}")
    st.text("Classification Report:")
    st.text(classification_report(y_test, y_pred))
    st.text("Confusion Matrix:")
    st.write(confusion_matrix(y_test, y_pred))
