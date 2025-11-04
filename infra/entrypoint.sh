#!/bin/bash
# ----------------------------------------------------------------------
# ¡CLAVE! set -x fuerza al shell a imprimir cada comando ejecutado (debugging)
# ----------------------------------------------------------------------
set -x 
set -e

# 1. Esperar a que MinIO esté completamente listo
echo "Esperando a que el servicio MinIO esté disponible..."
/usr/bin/env python3 -c "
# ... (código de espera a MinIO) ...
"
echo "MinIO está disponible."


# 2. Crear el Bucket si no existe

if aws s3api head-bucket --bucket "$MLFLOW_S3_BUCKET_NAME" --endpoint-url "$MLFLOW_S3_ENDPOINT_URL" 2>/dev/null; then
    echo "Bucket '$MLFLOW_S3_BUCKET_NAME' ya existe. Saltando la creación."
else
    echo "Bucket '$MLFLOW_S3_BUCKET_NAME' no existe. Creándolo..."
    aws s3 mb s3://"$MLFLOW_S3_BUCKET_NAME" --endpoint-url "$MLFLOW_S3_ENDPOINT_URL"
    echo "Bucket '$MLFLOW_S3_BUCKET_NAME' creado."
fi

# 3. Ejecutar el comando principal de MLflow
echo "Iniciando servidor MLflow"
mlflow server --backend-store-uri $MLFLOW_DB_URI --default-artifact-root s3://$MLFLOW_S3_BUCKET_NAME/experiments --host 0.0.0.0 --port 5000