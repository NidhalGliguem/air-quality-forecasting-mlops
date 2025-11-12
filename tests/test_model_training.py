"""
Tests unitaires pour l'entraînement du modèle
"""
import pytest
import pandas as pd
import numpy as np
import sys
import os

# CORRECTION : '..' au lieu de '...'
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'scripts'))

# CORRECTION : Importer depuis model_training (pas de tiret)
from model_training import prepare_features
from sklearn.ensemble import RandomForestRegressor

def test_prepare_features():
    """Test de la préparation des features"""
    # CORRECTION : Données complètes avec toutes les colonnes nécessaires
    test_data = pd.DataFrame({
        'CO(GT)': [1.0, 2.0, 3.0],
        'PT08.S1(CO)': [1000, 1100, 1200],
        'C6H6(GT)': [5.0, 6.0, 7.0],
        'NOx(GT)': [50, 60, 70],
        'NO2(GT)': [30, 40, 50],
        'T': [20, 21, 22],
        'RH': [60, 65, 70],
        'AH': [0.5, 0.6, 0.7],
        'Hour': [18, 19, 20],
        'DayOfWeek': [0, 1, 2],
        'Month': [3, 3, 3],
        'Season': [1, 1, 1],
        'Thermal_Comfort': [16, 17, 18],
        'Temp_Category_encoded': [0, 0, 0],
        'Humidity_Category_encoded': [1, 1, 1]
    })
    
    X, y, features = prepare_features(test_data)
    
    # Vérifications
    assert len(X) == len(y), "X et y ont des longueurs différentes"
    assert len(features) > 0, "Aucune feature sélectionnée"
    assert 'CO(GT)' not in features, "La target est dans les features"
    assert X.shape[1] == len(features), "Nombre de features incohérent"

def test_model_creation():
    """Test que le modèle peut être créé"""
    # Données d'entraînement minimales
    X_train = np.array([[1, 2], [3, 4], [5, 6], [7, 8]])
    y_train = np.array([1.0, 2.0, 3.0, 4.0])
    
    # Créer et entraîner le modèle
    model = RandomForestRegressor(n_estimators=10, random_state=42)
    model.fit(X_train, y_train)
    
    # Vérifications
    assert hasattr(model, 'predict'), "Le modèle ne peut pas faire de prédictions"
    assert isinstance(model, RandomForestRegressor), "Mauvais type de modèle"
    
    # Test de prédiction
    predictions = model.predict(X_train)
    assert len(predictions) == len(y_train), "Les prédictions ont la mauvaise longueur"
    assert all(np.isfinite(predictions)), "Prédictions non finies"

def test_model_prediction_shape():
    """Test que les prédictions ont la bonne forme"""
    X_test = np.array([[2, 3], [4, 5]])
    y_test = np.array([1.5, 2.5])
    
    model = RandomForestRegressor(n_estimators=10, random_state=42)
    model.fit(X_test, y_test)
    predictions = model.predict(X_test)
    
    assert predictions.shape == y_test.shape, "Mauvaise forme des prédictions"
    assert len(predictions) == 2, "Nombre de prédictions incorrect"

if __name__ == "__main__":
    pytest.main([__file__, "-v"])