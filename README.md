# ml-experiment-server: Plataforma de Tracking de MLOps desacoplada

Este repositorio presenta una arquitectura de MLOps robusta y centralizada diseñada para la **gestión escalable de experimentos de Machine Learning**. El objetivo principal es **desacoplar** el código del modelo de la infraestructura de almacenamiento y tracking.

La plataforma simula un entorno de producción en la nube (AWS) utilizando Docker Compose para la persistencia de datos y artefactos.


## 🏛️ Arquitectura Desacoplada

La plataforma se compone de tres servicios persistentes y gestionados por Docker Compose, separados de tu entorno de desarrollo local (WSL/Python):

1. **Backend Store (PostgreSQL)**: Almacena metadatos (métricas, parámetros, Run IDs).

2. **Artifact Store (MinIO)**: Servidor de almacenamiento de objetos compatible con S3, utilizado para guardar modelos y artefactos binarios.

3. **Tracking Server (MLflow)**: El servidor que expone la API y coordina la escritura de datos en PostgreSQL y MinIO.


## ⚙️ Quickstart: Uso de la Plataforma

### 1. Configuración de Credenciales

Para mantener la seguridad, todas las credenciales se almacenan en el archivo `.env` en la raíz del repositorio y se cargan dinámicamente.

Cree el archivo `.env` en la raíz de su proyecto con el contenido indicado en el archivo `env_example.txt`.

2. Inicializar la Infraestructura
Levante los tres servicios persistentes con Docker Compose. Al usar `--env-file`, se cargan las credenciales y se resuelven los nombres de servicio (`mlflow_db`, `minio`).

```bash
docker compose -f infra/docker-compose.yml --env-file ./.env up -d --build
```

Una vez que los contenedores estén en estado "running":

- **Tracking Server (UI)**: http://localhost:5000

- **Artifact Store (MinIO UI)**: http://localhost:9001

## 3. Configuración del Cliente (Python)

El proyecto cliente (projects/time-series/) se conecta a la plataforma. El script `train.py` ya comple incluye la siguiente configuración para establecer correctamente las conexiones necesarias.

1. Cargar las credenciales de `.env` usando `python-dotenv`.

2. Configurar el tracking_uri de MLflow a la dirección del servidor.

3. Configurar la URL del Artifact Store (MLFLOW_S3_ENDPOINT_URL) para Boto3.


```python
import mlflow
import os
from dotenv import load_dotenv, find_dotenv

# 1. Cargar Variables de Entorno desde el archivo .env en la raíz
# La función find_dotenv() lo busca automáticamente en la jerarquía de carpetas
load_dotenv(find_dotenv()) 

# 2. Configurar el Cliente MLflow
mlflow.set_tracking_uri(os.environ.get('REMOTE_TRACKING_URI'))

# 3. Configurar Boto3/S3 para la subida de artefactos (Necesario para MinIO)
os.environ["MLFLOW_S3_ENDPOINT_URL"] = os.environ.get('MLFLOW_S3_ENDPOINT_URL')
# Las claves de acceso ya se cargaron con load_dotenv()
```

Para añadir nuevos proyectos se debe asegurar de integrar un bloque de código de configuración como el del ejemplo anterior.

## 4. Ejecutar el Experimento
Ejecute el pipeline del proyecto cliente para registrar los resultados en la infraestructura remota:

```bash
# 1. Ejecutar el Procesamiento de Datos (Crea final_features.csv)
python projects/time-series/src/data_processor.py

# 2. Ejecutar el Entrenamiento y Registro REMOTO
python projects/time-series/src/train.py
```

Después de la ejecución, PostgreSQL contendrá las métricas de RMSE/MAPE y MinIO contendrá los modelos XGBoost y Regresión Lineal.