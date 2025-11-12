"""
Tests unitaires pour le preprocessing des données
"""
import pytest
import pandas as pd
import numpy as np
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'scripts'))

from data_preprocessing import clean_data, create_features

def test_clean_data():
    """Test que le nettoyage fonctionne correctement"""
    # CORRECTION : Inclure TOUTES les colonnes nécessaires
    test_data = pd.DataFrame({
        'Date': ['10/03/2004'] * 5,
        'Time': ['18.00.00'] * 5,
        'CO(GT)': [1.0, -200, 2.0, -200, 3.0],
        'PT08.S1(CO)': [1000, 1100, -200, 1200, 1300],
        'NMHC(GT)': [100, 200, 300, 400, 500],
        'C6H6(GT)': [5.0, 6.0, 7.0, -200, 8.0],
        'PT08.S2(NMHC)': [800, 900, 1000, 1100, 1200],
        'NOx(GT)': [50, -200, 70, 80, 90],        # COLONNE AJOUTÉE
        'PT08.S3(NOx)': [700, 800, 900, 1000, 1100],
        'NO2(GT)': [30, -200, 50, 60, 70],        # COLONNE AJOUTÉE
        'PT08.S4(NO2)': [600, 700, 800, 900, 1000],
        'PT08.S5(O3)': [500, 600, 700, 800, 900],
        'T': [20, 21, 22, 23, 24],
        'RH': [60, 65, 70, 75, 80],
        'AH': [0.5, 0.6, 0.7, 0.8, 0.9]
    })
    
    # Appliquer le nettoyage
    cleaned = clean_data(test_data)
    
    # Vérifications
    assert len(cleaned) > 0, "Le nettoyage a supprimé toutes les données"
    # Vérifier qu'il n'y a plus de -200 dans les colonnes principales
    for col in ['CO(GT)', 'NOx(GT)', 'NO2(GT)']:
        if col in cleaned.columns:
            assert -200 not in cleaned[col].values, f"Valeurs -200 encore présentes dans {col}"

def test_create_features():
    """Test que la création de features fonctionne"""
    test_data = pd.DataFrame({
        'Date': ['10/03/2004', '11/03/2004'],
        'Time': ['18.00.00', '19.00.00'],
        'T': [20, 22],
        'RH': [60, 65],
        'AH': [0.5, 0.6]
    })
    
    # Créer les features
    featured = create_features(test_data)
    
    # Vérifier que les nouvelles colonnes existent
    expected_columns = ['DateTime', 'Hour', 'DayOfWeek', 'Month', 'Season', 'Thermal_Comfort']
    for col in expected_columns:
        assert col in featured.columns, f"Colonne {col} manquante"
    
    # Vérifier les types
    assert pd.api.types.is_datetime64_any_dtype(featured['DateTime']), "DateTime n'est pas datetime"

def test_feature_engineering():
    """Test des calculs de features"""
    test_data = pd.DataFrame({
        'Date': ['10/03/2004'],
        'Time': ['18.00.00'],
        'T': [20],
        'RH': [60]
    })
    
    featured = create_features(test_data)
    
    # Vérifier le calcul de Thermal_Comfort
    expected_comfort = 20 - (100 - 60)/10  # 20 - 4 = 16
    assert abs(featured['Thermal_Comfort'].iloc[0] - expected_comfort) < 0.001, "Thermal_Comfort mal calculé"
    
    # Vérifier l'heure
    assert featured['Hour'].iloc[0] == 18, "Heure incorrecte"

if __name__ == "__main__":
    pytest.main([__file__, "-v"])