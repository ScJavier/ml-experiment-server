import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error
import mlflow
import mlflow.sklearn
import mlflow.prophet 
from prophet import Prophet
import xgboost as xgb
import warnings
import time
import os
from dotenv import load_dotenv

load_dotenv()

warnings.filterwarnings("ignore")

TARGET_COL = 'demand_mw'

TEST_SIZE_HOURS = 24 * 90 
MLFLOW_EXPERIMENT_NAME = "Demand_Forecast"


# --- 1. MÉTRICAS DE EVALUACIÓN ---
def calculate_metrics(y_true, y_pred):
    """Calcula y devuelve métricas clave de forecasting."""
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    
    y_true_clean = np.where(y_true == 0, 1e-6, y_true) 
    mape = np.mean(np.abs((y_true - y_pred) / y_true_clean)) * 100
    
    metrics = {
        "RMSE": rmse,
        "MAE": mae,
        "MAPE": mape
    }
    return metrics


# --- 2. FUNCIONES DE LOGGING EN MLflow ---
def log_mlflow_run(model, run_name, model_type, params, metrics, X_train=None, y_train=None):
    """Inicializa una corrida de MLflow y registra todo."""
    
    signature = None
    input_example = None
    if X_train is not None and y_train is not None:
        from mlflow.models.signature import infer_signature
        signature = infer_signature(X_train, y_train)
        input_example = X_train.head(1) 

    with mlflow.start_run(run_name=run_name):
        print(f"\n--- Iniciando corrida MLflow para: {run_name} ---")
        
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        print(f"Métricas registradas: RMSE={metrics['RMSE']:.2f}, MAPE={metrics['MAPE']:.2f}%")
        
        log_kwargs = {
            "name": "model",
            "signature": signature,
            "input_example": input_example
        }
        
        if model_type == 'sklearn' or model_type == 'xgboost':
            mlflow.sklearn.log_model(model, **log_kwargs)
        elif model_type == 'prophet':
            mlflow.prophet.log_model(model, **log_kwargs)
            
        print(f"Modelo {run_name} registrado exitosamente como artefacto.")


# --- 3. FUNCIONES DE ENTRENAMIENTO Y EVALUACIÓN DE MODELOS ---
def run_prophet_model(train_df, test_df):
    """Entrena y evalúa un modelo Prophet."""
    model_name = "Prophet_Base"
    start_time = time.time()
    print(f"\n[INFO PROPHET] Iniciando entrenamiento para {model_name}...")
    
    prophet_df = train_df[[TARGET_COL]].reset_index()
    prophet_df.columns = ['ds', 'y']
    
    prophet_params = {
        'seasonality_mode': 'additive',
        'yearly_seasonality': True,
        'weekly_seasonality': True,
        'daily_seasonality': True,
        'growth': 'linear'
    }
    
    model = Prophet(**prophet_params)
    model.fit(prophet_df)
    
    print(f"[INFO PROPHET] Entrenamiento finalizado en ... segundos. Generando predicciones...")
    
    future_dates = pd.to_datetime(test_df.index) 
    future = pd.DataFrame({'ds': future_dates})
    
    if future.empty:
        raise ValueError("DEBUG: El DataFrame 'future' sigue vacío a pesar de la conversión.")

    forecast = model.predict(future) 
    y_pred_prophet = forecast['yhat'].values
    
    metrics = calculate_metrics(test_df[TARGET_COL].values, y_pred_prophet)
    
    log_mlflow_run(model, model_name, 'prophet', prophet_params, metrics, prophet_df[['ds']], prophet_df['y'])
    print(f"[INFO PROPHET] Corrida {model_name} completada.")



def run_xgboost_model(train_df, test_df):
    """Entrena y evalúa un modelo XGBoost (usando features ingenierizadas)."""
    model_name = "XGBoost_Features"
    start_time = time.time()
    print(f"\n[INFO XGBOOST] Iniciando entrenamiento para {model_name}...")
    
    features = [col for col in train_df.columns if col != TARGET_COL]
    
    X_train, y_train = train_df[features], train_df[TARGET_COL]
    X_test, y_test = test_df[features], test_df[TARGET_COL]
    
    xgb_params = {
        'n_estimators': 500,
        'max_depth': 8,
        'learning_rate': 0.05,
        'objective': 'reg:squarederror',
        'early_stopping_rounds': 50
    }
    
    model = xgb.XGBRegressor(**xgb_params)
    
    model.fit(
        X_train, 
        y_train, 
        eval_set=[(X_test, y_test)], 
        verbose=False
    )
    
    end_time = time.time()
    print(f"[INFO XGBOOST] Entrenamiento finalizado en {end_time - start_time:.2f} segundos. Generando predicciones...")
    
    y_pred_xgb = model.predict(X_test)
    
    metrics = calculate_metrics(y_test, y_pred_xgb)
    
    log_mlflow_run(model, model_name, 'xgboost', xgb_params, metrics, X_train, y_train)
    print(f"[INFO XGBOOST] Corrida {model_name} completada.")


# --- 4. FUNCIÓN PRINCIPAL ---
def main():

    print("[INICIO] Iniciando script de entrenamiento y logging de MLflow.") 
    
    try:
        df = pd.read_csv('projects/time-series/data/final_features.csv', index_col='datetime', parse_dates=True)
        print(f"[INFO DATOS] Datos cargados. Total de registros: {len(df)}")
    except FileNotFoundError:
        print("Error: 'projects/time-series/data/final_features.csv' no encontrado...")
        return
    
    if len(df) == 0:
        print("ERROR FATAL: El DataFrame cargado está vacío. Revisa src/data_processor.py.")
        return

    split_date = df.index[-TEST_SIZE_HOURS]
    train_df = df.loc[df.index < split_date].copy()
    test_df = df.loc[df.index >= split_date].copy()
    
    if len(train_df) == 0 or len(test_df) == 0:
        print("ERROR FATAL: El conjunto de entrenamiento o prueba está vacío. Revisa la lógica de división o el preprocesamiento de features.")
        return
    
    print(f"[INFO DATOS] División completada. Train: {len(train_df)} | Test: {len(test_df)}")
    
    mlflow.set_tracking_uri(os.environ['REMOTE_TRACKING_URI'])    
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
        
    run_prophet_model(train_df, test_df)
    
    run_xgboost_model(train_df, test_df)
    
    print("\n[FIN] Todas las corridas de modelos han finalizado y han sido registradas en MLflow.")

if __name__ == '__main__':
    main()