import pandas as pd
import numpy as np
import os
from kagglehub import KaggleDatasetAdapter, load_dataset


KAGGLE_DATASET = "robikscube/hourly-energy-consumption"
KAGGLE_FILE_PATH = "PJM_Load_hourly.csv" 
DATA_PATH = "./projects/time-series/data/raw_demand.csv"
PROCESSED_PATH = "./projects/time-series/data/processed_demand.csv"

def download_and_save_data():
    """Descarga el archivo CSV desde KaggleHub y lo guarda en la carpeta data/."""
    try:
        print(f"Descargando datos del dataset de Kaggle: {KAGGLE_DATASET}/{KAGGLE_FILE_PATH}")
        
        df = load_dataset(
            KaggleDatasetAdapter.PANDAS,
            KAGGLE_DATASET,
            KAGGLE_FILE_PATH
        )
        
        os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
        
        df.to_csv(DATA_PATH, index=False)
        print(f"Datos descargados y guardados en: {DATA_PATH}")
        return df
    
    except Exception as e:
        print(f"Error al descargar o guardar los datos de Kaggle: {e}")
        print("Asegúrate de tener la librería 'kagglehub[pandas-datasets]' instalada.")
        return None

def initial_process_data(df: pd.DataFrame) -> pd.DataFrame:
    """Realiza la limpieza inicial y asegura el formato de serie de tiempo."""
    
    if df is None or df.empty:
        return None
        
    df.columns = ['datetime', 'demand_mw']
    
    df['datetime'] = pd.to_datetime(df['datetime'])
    df_processed = df.set_index('datetime').sort_index()
    
    df_processed['demand_mw'] = pd.to_numeric(df_processed['demand_mw'], errors='coerce')
    
    if df_processed.isnull().values.any():
        print("Advertencia: Se encontraron y rellenaron valores nulos.")
        df_processed['demand_mw'] = df_processed['demand_mw'].interpolate(method='time')
    
    print("Preprocesamiento inicial completado.")
    return df_processed


def create_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Crea características de tiempo a partir del índice datetime."""
    df['hour'] = df.index.hour
    df['dayofweek'] = df.index.dayofweek
    df['dayofyear'] = df.index.dayofyear
    df['month'] = df.index.month
    df['year'] = df.index.year
    df['quarter'] = df.index.quarter

    df['weekofyear'] = df.index.isocalendar().week.astype(int) 
    
    df['is_weekend'] = df.index.dayofweek.isin([5, 6]).astype(int) 
    
    df['sin_hour'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['cos_hour'] = np.cos(2 * np.pi * df['hour'] / 24)

    return df


def create_lag_and_rolling_features(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    """Crea características de desfase (lag) y ventana deslizante (rolling)."""
    
    df['lag1'] = df[target_col].shift(1)
    df['lag24'] = df[target_col].shift(24)
    df['lag168'] = df[target_col].shift(168)
    
    df['rolling_mean_24'] = df[target_col].shift(1).rolling(window=24).mean()
    df['rolling_std_168'] = df[target_col].shift(1).rolling(window=168).std()
    
    return df


def create_features(df: pd.DataFrame, target_col: str = 'demand_mw') -> pd.DataFrame:
    """Combina la creación de todas las características de forecasting."""
    
    df_with_features = create_time_features(df.copy())
    df_with_features = create_lag_and_rolling_features(df_with_features, target_col)
    
    df_with_features = df_with_features.dropna()
    
    return df_with_features


if __name__ == '__main__':
    
    raw_df = download_and_save_data()
    
    if raw_df is not None:
        processed_df = initial_process_data(raw_df)
        
        if processed_df is not None:
            processed_df.to_csv(PROCESSED_PATH)
            print("\n--- ¡ÉXITO! ---")
            print(f"Datos listos en: {PROCESSED_PATH}")
            print(processed_df.head())
        else:
            print("Fallo en el procesamiento de datos.")

    if raw_df is not None:
        processed_df = initial_process_data(raw_df)
        
        if processed_df is not None:
            final_df = create_features(processed_df, target_col='demand_mw')
            
            FINAL_PATH = "projects/time-series/data/final_features.csv"
            final_df.to_csv(FINAL_PATH)
            
            print("\n--- ¡ÉXITO! ---")
            print("Feature Engineering completado. DataFrame listo para modelos ML.")
            print(f"DataFrame final con {final_df.shape[1]} columnas guardado en: {FINAL_PATH}")
            print(final_df.head())
        else:
            print("Fallo en el procesamiento de datos.")