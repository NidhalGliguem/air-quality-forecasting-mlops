"""
Script d'entraînement du modèle ML
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os

def load_processed_data(file_path):
    """Charger les données préprocessées"""
    return pd.read_csv(file_path)

def prepare_features(df, target='CO(GT)'):
    """Préparer les features pour l'entraînement"""
    features = [
        'PT08.S1(CO)', 'C6H6(GT)', 'NOx(GT)', 'NO2(GT)', 'T', 'RH', 'AH',
        'Hour', 'DayOfWeek', 'Month', 'Season', 'Thermal_Comfort',
        'Temp_Category_encoded', 'Humidity_Category_encoded'
    ]
    
    # Garder seulement les features existantes
    features = [f for f in features if f in df.columns]
    
    X = df[features]
    y = df[target]
    
    return X, y, features

def train_model(X_train, y_train):
    """Entraîner le modèle Random Forest"""
    model = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        max_depth=10,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X_test, y_test):
    """Évaluer les performances du modèle"""
    y_pred = model.predict(X_test)
    
    metrics = {
        'mae': mean_absolute_error(y_test, y_pred),
        'mse': mean_squared_error(y_test, y_pred),
        'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
        'r2': r2_score(y_test, y_pred)
    }
    
    return metrics, y_pred

def training_pipeline(data_path, models_dir):
    """Pipeline complet d'entraînement"""
    print("🤖 Début de l'entraînement...")
    
    # Chargement des données
    df = load_processed_data(data_path)
    print(f"✅ Données chargées : {df.shape}")
    
    # Préparation des features
    X, y, features = prepare_features(df)
    print(f"✅ Features préparées : {len(features)} variables")
    
    # Split train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"✅ Données splitées : Train {X_train.shape}, Test {X_test.shape}")
    
    # Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("✅ Données normalisées")
    
    # Entraînement
    model = train_model(X_train_scaled, y_train)
    print("✅ Modèle entraîné")
    
    # Évaluation
    metrics, y_pred = evaluate_model(model, X_test_scaled, y_test)
    print("📊 PERFORMANCES DU MODÈLE :")
    print(f"   R² Score: {metrics['r2']:.3f}")
    print(f"   MAE: {metrics['mae']:.3f}")
    print(f"   RMSE: {metrics['rmse']:.3f}")
    
    # Importance des features
    feature_importance = pd.DataFrame({
        'feature': features,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\n🔍 TOP 5 FEATURES IMPORTANTES :")
    for i, row in feature_importance.head().iterrows():
        print(f"   {row['feature']}: {row['importance']:.3f}")
    
    # Sauvegarde
    os.makedirs(models_dir, exist_ok=True)
    joblib.dump(model, os.path.join(models_dir, 'pollution_model.pkl'))
    joblib.dump(scaler, os.path.join(models_dir, 'scaler.pkl'))
    feature_importance.to_csv(os.path.join(models_dir, 'feature_importance.csv'), index=False)
    
    print(f"✅ Modèle sauvegardé dans : {models_dir}")
    
    return model, scaler, metrics

if __name__ == "__main__":
    data_file = "data/processed/air_quality_processed.csv"
    models_directory = "models"
    train_model, train_scaler, train_metrics = training_pipeline(data_file, models_directory)