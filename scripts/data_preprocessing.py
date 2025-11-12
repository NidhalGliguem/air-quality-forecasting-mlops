"""
Script de preprocessing des données de qualité d'air
"""
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder
import os

def load_data(file_path):
    """Charger les données depuis le fichier CSV"""
    return pd.read_csv(file_path, sep=';', decimal=',')

def clean_data(df):
    """Nettoyer les données et gérer les valeurs manquantes"""
    df_clean = df.copy()
    
    # Supprimer les colonnes vides
    df_clean = df_clean.dropna(axis=1, how='all')
    df_clean = df_clean.drop(columns=['Unnamed: 15', 'Unnamed: 16'], errors='ignore')
    
    # Stratégie améliorée pour les valeurs -200
    important_vars = ['CO(GT)', 'PT08.S1(CO)', 'C6H6(GT)', 'NOx(GT)', 'NO2(GT)']
    df_clean['bad_count'] = (df_clean[important_vars] == -200).sum(axis=1)
    df_clean = df_clean[df_clean['bad_count'] < 3]
    
    # Remplacer -200 par NaN puis imputer
    for col in important_vars:
        df_clean[col] = df_clean[col].replace(-200, np.nan)
        if df_clean[col].isna().sum() > 0:
            imputer = SimpleImputer(strategy='median')
            df_clean[col] = imputer.fit_transform(df_clean[[col]])
    
    df_clean = df_clean.drop('bad_count', axis=1)
    return df_clean

def create_features(df):
    """Créer les features temporelles et météo"""
    df_featured = df.copy()
    
    # Conversion datetime
    df_featured['DateTime'] = pd.to_datetime(
        df_featured['Date'] + ' ' + df_featured['Time'], 
        format='%d/%m/%Y %H.%M.%S', errors='coerce'
    )
    
    # Features temporelles
    df_featured['Hour'] = df_featured['DateTime'].dt.hour
    df_featured['DayOfWeek'] = df_featured['DateTime'].dt.dayofweek
    df_featured['Month'] = df_featured['DateTime'].dt.month
    df_featured['Season'] = df_featured['Month'] % 12 // 3 + 1
    
    # Features météo
    df_featured['Thermal_Comfort'] = df_featured['T'] - (100 - df_featured['RH'])/10
    
    # Catégoriser température et humidité
    df_featured['Temp_Category'] = pd.cut(df_featured['T'], 
                                        bins=[-10, 10, 20, 30, 50], 
                                        labels=['Froid', 'Doux', 'Chaud', 'Très_chaud'])
    
    df_featured['Humidity_Category'] = pd.cut(df_featured['RH'], 
                                           bins=[0, 30, 60, 100], 
                                           labels=['Sec', 'Confort', 'Humide'])
    
    # Encodage des catégories
    for col in ['Temp_Category', 'Humidity_Category']:
        le = LabelEncoder()
        df_featured[col + '_encoded'] = le.fit_transform(df_featured[col].astype(str))
    
    return df_featured

def preprocess_pipeline(input_path, output_path):
    """Pipeline complet de preprocessing"""
    print("🔧 Début du preprocessing...")
    
    # Chargement
    df = load_data(input_path)
    print(f"✅ Données chargées : {df.shape}")
    
    # Nettoyage
    df_clean = clean_data(df)
    print(f"✅ Données nettoyées : {df_clean.shape}")
    
    # Feature engineering
    df_final = create_features(df_clean)
    print(f"✅ Features créées : {df_final.shape}")
    
    # Sauvegarde
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_final.to_csv(output_path, index=False)
    print(f"✅ Données sauvegardées : {output_path}")
    
    return df_final

if __name__ == "__main__":
    # Exemple d'utilisation
    input_file = "data/AirQualityUCI.csv"
    output_file = "data/processed/air_quality_processed.csv"
    preprocess_pipeline(input_file, output_file)