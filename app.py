# -*- coding: utf-8 -*-
"""
Created on Sat Dec 13 19:07:29 2025

@author: shaolk
"""

import numpy as np
import pickle
import streamlit as st # Used for creating the web page

# loading the saved model
loaded_model = pickle.load(open('trained_model.sav', 'rb'))

# Creating a function for prediction
def diabetes_prediction(input_data):
    
    # changing the input_data to numpy array
    input_data_as_numpy_array = np.asarray(input_data)

    # reshape the array as we are predicting for one instance
    input_data_reshaped = input_data_as_numpy_array.reshape(1,-1)

    prediction = loaded_model.predict(input_data_reshaped)
    print(prediction)

    if (prediction[0] == 0):
      return 'The person is not diabetic'
    else:
      return 'The person is diabetic'
      


def main():
    
    # Giving a title
    st.title('Diabetes Prediction Web App')
    
    # Getting the inputs from user
    Pregnancies	= st.text_input('Number of pregnancies')
    Glucose	= st.text_input('Blood glucose level')
    BloodPressure = st.text_input('Blood pressre level')
    SkinThickness = st.text_input('Skin thickness level')
    Insulin	= st.text_input('Insulin level')
    BMI	= st.text_input('BMI level')
    DiabetesPedigreeFunction = st.text_input('Diabetes pedigree function level')
    Age = st.text_input('Age')
    
    # Code for prediction
    diagnosis = ''
    
    # Creating a button for prediction
    if st.button('Diabetes Test Result'):
        diagnosis = diabetes_prediction([Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age])
        
    st.success(diagnosis)
    

if __name__ == '__main__':
    main()