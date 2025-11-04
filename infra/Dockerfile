# Dockerfile para mlflow_server

FROM python:3.10-slim

# Instalar dependencias necesarias para MLflow y MinIO/S3
RUN pip install --no-cache-dir \
    mlflow \
    psycopg2-binary \
    boto3 \
    minio \
    awscli # Necesario para el comando de creación del bucket

WORKDIR /app

# ----------------------------------------------------------------------
# PASO DE AUTOMATIZACIÓN DE BUCKET
# ----------------------------------------------------------------------

# Creamos un script de entrada que se ejecutará antes del servidor MLflow
COPY entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]