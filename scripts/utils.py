"""
Fonctions utilitaires pour le projet
"""
import pandas as pd
import joblib
import numpy as np

def load_model(model_path, scaler_path):
    """Charger le modèle et le scaler sauvegardés"""
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    return model, scaler

def predict_pollution(model, scaler, features):
    """Faire une prédiction avec le modèle"""
    features_scaled = scaler.transform([features])
    prediction = model.predict(features_scaled)
    return prediction[0]

def get_feature_names():
    """Retourner la liste des features utilisées"""
    return [
        'PT08.S1(CO)', 'C6H6(GT)', 'NOx(GT)', 'NO2(GT)', 'T', 'RH', 'AH',
        'Hour', 'DayOfWeek', 'Month', 'Season', 'Thermal_Comfort',
        'Temp_Category_encoded', 'Humidity_Category_encoded'
    ]