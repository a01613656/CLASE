import streamlit as st
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

st.title('Predicción de condición física')
st.header('Datos de evaluación')

def user_input_features():
    age = st.number_input('Edad:', 18, 79, 25)
    height_cm = st.number_input('Altura (cm):', 150, 199, 175)
    weight_kg = st.number_input('Peso (kg):', 30, 250, 75)
    heart_rate = st.number_input('Frecuencia cardíaca en reposo:', 45.0, 120.0, 70.0)
    blood_pressure = st.number_input('Presión arterial sistólica (mmHg):', 90.0, 180.0, 120.0)
    sleep_hours = st.number_input('Horas de sueño:', 4.0, 12.0, 8.0)
    nutrition_quality = st.slider('Calidad nutricional:', 0.0, 10.0, 7.0)
    activity_index = st.slider('Nivel de actividad física:', 1.0, 5.0, 3.0)
    smokes = st.selectbox('¿Fuma?', ['No', 'Sí'])
    gender = st.selectbox('Género:', ['M', 'F'])

    user_input_data = {'age': age,
                       'height_cm': height_cm,
                       'weight_kg': weight_kg,
                       'heart_rate': heart_rate,
                       'blood_pressure': blood_pressure,
                       'sleep_hours': sleep_hours,
                       'nutrition_quality': nutrition_quality,
                       'activity_index': activity_index,
                       'smokes': 1 if smokes == 'Sí' else 0,
                       'gender': 1 if gender == 'M' else 0}

    features = pd.DataFrame(user_input_data, index=[0])
    return features

df = user_input_features()

fitness = pd.read_csv('Fitness_Classification.csv')
fitness['sleep_hours'] = fitness['sleep_hours'].fillna(fitness['sleep_hours'].mean())
fitness['smokes'] = fitness['smokes'].map({'yes': 1, 'no': 0, '1': 1, '0': 0})
fitness['gender'] = fitness['gender'].map({'M': 1, 'F': 0})

X = fitness.drop(columns='is_fit')
Y = fitness['is_fit']

classifier = DecisionTreeClassifier(max_depth=5, criterion='gini', min_samples_leaf=10, max_features=5, random_state=0)
classifier.fit(X, Y)

if st.button('Predecir'):
    prediction = classifier.predict(df)
    st.subheader('Predicción')
    if prediction[0] == 0:
        st.error('No en forma')
    else:
        st.success('En forma')

st.caption('Predicción educativa basada en datos simulados. No es una evaluación médica.')
