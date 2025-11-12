"""
Test de diagnostic
"""
import sys
import os

print("🔍 DIAGNOSTIC DU SYSTÈME")

# Test 1: Import de base
try:
    import pandas as pd
    import numpy as np
    from sklearn.ensemble import RandomForestRegressor
    print("✅ Tous les imports de base fonctionnent")
except ImportError as e:
    print(f"❌ Erreur d'import: {e}")

# Test 2: Accès aux scripts
try:
    sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'scripts'))
    from data_preprocessing import clean_data
    from model_training import prepare_features
    print("✅ Import des scripts réussi")
except ImportError as e:
    print(f"❌ Erreur d'import des scripts: {e}")

# Test 3: Modèle simple
try:
    X = np.array([[1, 2], [3, 4]])
    y = np.array([1, 2])
    model = RandomForestRegressor(n_estimators=10)
    model.fit(X, y)
    predictions = model.predict(X)
    print("✅ Modèle ML fonctionne")
except Exception as e:
    print(f"❌ Erreur modèle: {e}")

print("🎯 Diagnostic terminé!")