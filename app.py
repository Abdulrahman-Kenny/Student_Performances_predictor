import streamlit as st
import joblib 
import numpy as np 

#### Loading models and scalers
reg_model = joblib.load('student_reg_model.pkl')
clf_model = joblib.load('student_clf_model.pkl')
scaler_reg = joblib.load('scaler_reg.pkl')
scaler_clf = joblib.load('scaler_clf.pkl')

st.title("Student Performance Predictor")
st.write('Fill in the Student detail below ')

### Input
gender = st.selectbox('Gender',["Female","Male"])
ethnicity = st.selectbox("Race/Ethnicity", ["Group A", "Group B", "Group C", "Group D", "Group E"])
parental_edu = st.selectbox("Parental Level of Education", [0, 1, 2, 3, 4, 5])
lunch = st.selectbox("Lunch Type", ["Standard", "Free/Reduced"])
test_prep = st.selectbox("Test Preparation Course", ["Completed", "None"])
consistency = st.slider("Consistency Score", 0.0, 10.0, 5.0)
# Build feature array
if st.button("Predict"):

    # Encode gender
    gender_female = 1 if gender == "Female" else 0
    gender_male = 1 if gender == "Male" else 0

    # Encode ethnicity
    eth_a = 1 if ethnicity == "Group A" else 0
    eth_b = 1 if ethnicity == "Group B" else 0
    eth_c = 1 if ethnicity == "Group C" else 0
    eth_d = 1 if ethnicity == "Group D" else 0
    eth_e = 1 if ethnicity == "Group E" else 0

    # Encode lunch
    lunch_standard = 1 if lunch == "Standard" else 0
    lunch_free = 1 if lunch == "Free/Reduced" else 0

    # Encode test prep
    prep_completed = 1 if test_prep == "Completed" else 0
    prep_none = 1 if test_prep == "None" else 0

    # Final feature array — must match column order exactly
    features = np.array([[parental_edu, consistency,
                          gender_female, gender_male,
                          eth_a, eth_b, eth_c, eth_d, eth_e,
                          lunch_free, lunch_standard,
                          prep_completed, prep_none]])

    # Regression prediction
    features_reg_scaled = scaler_reg.transform(features)
    predicted_score = reg_model.predict(features_reg_scaled)[0]

    # Classification prediction
    features_clf_scaled = scaler_clf.transform(features)
    predicted_result = clf_model.predict(features_clf_scaled)[0]
    result_label = "✅ PASS" if predicted_result == 1 else "❌ FAIL"

    # Display
    st.success(f"📊 Predicted Average Score: {predicted_score:.1f}")
    st.success(f"🎓 Result: {result_label}")