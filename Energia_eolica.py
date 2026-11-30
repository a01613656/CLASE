import numpy as np
import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression

st.write(''' # Eficiencia energética de una turbina ''')
st.image("turbina.png", caption="Energía eólica")

st.header('Ingresa los datos')

def datos_usuario():

    viento = st.number_input('Velocidad del viento (m/s):')
    temperatura = st.number_input('Temperatura ambiente (°C):')
    presion = st.number_input('Presión atmosférica (hPa):')

    datos = {'Velocidad_Viento_ms': viento,
             'Temperatura_Ambiente_C': temperatura,
             'Presion_Atmosferica_hPa': presion}

    valores = pd.DataFrame(datos, index=[0])

    return valores

df = datos_usuario()

energia = pd.read_csv('Energia_eolica_final.csv')

X = energia.drop(columns='Eficiencia_Energetica_kWh')
Y = energia['Eficiencia_Energetica_kWh']

modelo = LinearRegression()
modelo.fit(X, Y)

prediccion = modelo.predict(df)

st.subheader('Resultado')
st.write('Eficiencia energética estimada (kWh):')
st.write(round(prediccion[0], 2))
