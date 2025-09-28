
# 🌸 PROYECTO IRIS ML API CON DOCKER
# ===================================

## Archivos generados:
- app.py                 -> Aplicación Flask
- modelo_iris.pkl        -> Modelo entrenado
- model_info.json        -> Información del modelo
- Dockerfile            -> Configuración Docker
- requirements.txt      -> Dependencias Python
- docker-compose.yml    -> Orquestación Docker
- test_api.py           -> Script de pruebas

## Para ejecutar localmente (sin Docker):
```bash
python app.py
```

## Para ejecutar con Docker:

### Opción 1: Docker directo
```bash
# Construir imagen
docker build -t iris-api .

# Ejecutar contenedor
docker run -p 5000:5000 iris-api
```

### Opción 2: Docker Compose
```bash
docker-compose up --build
```

## Para probar la API:

### Con Python:
```bash
python test_api.py
```

### Con curl:
```bash
# Información de la API
curl -X GET http://localhost:5000/

# Realizar predicción
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [5.1, 3.5, 1.4, 0.2]}'
```

## Endpoints disponibles:
- GET /           -> Información de la API
- GET /health     -> Estado de salud
- POST /predict   -> Realizar predicción

## Formato de entrada para predicción:
{
  "features": [sepal_length, sepal_width, petal_length, petal_width]
}

## Respuesta de predicción:
{
  "prediction": "setosa",
  "prediction_index": 0,
  "confidence": 0.95,
  "probabilities": {
    "setosa": 0.95,
    "versicolor": 0.03,
    "virginica": 0.02
  },
  "input_features": {
    "sepal length (cm)": 5.1,
    "sepal width (cm)": 3.5,
    "petal length (cm)": 1.4,
    "petal width (cm)": 0.2
  }
}
