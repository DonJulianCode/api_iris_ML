
from flask import Flask, request, jsonify
import joblib
import numpy as np
import json
import os
import warnings

# Suprimir advertencias de sklearn
warnings.filterwarnings('ignore')

# Inicializar Flask
app = Flask(__name__)

# Variables globales para el modelo
model = None
model_info = None

def load_model_and_info():
    """Cargar el modelo y la información de manera segura"""
    global model, model_info
    try:
        # Cargar modelo
        model_path = 'modelo_iris.pkl'
        if os.path.exists(model_path):
            model = joblib.load(model_path)
            print("✅ Modelo cargado correctamente")
        else:
            print(f"❌ No se encontró el archivo {model_path}")
            return False
        
        # Cargar información del modelo
        info_path = 'model_info.json'
        if os.path.exists(info_path):
            with open(info_path, 'r') as f:
                model_info = json.load(f)
            print("✅ Información del modelo cargada correctamente")
        else:
            print(f"❌ No se encontró el archivo {info_path}")
            # Crear información básica si no existe
            model_info = {
                'feature_names': ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)'],
                'target_names': ['setosa', 'versicolor', 'virginica'],
                'n_features': 4,
                'accuracy': 0.95
            }
            print("⚠️ Usando información básica del modelo")
        
        return True
    except Exception as e:
        print(f"❌ Error cargando modelo: {str(e)}")
        return False

# Cargar modelo al iniciar la aplicación
model_loaded = load_model_and_info()

@app.route('/')
def home():
    """Endpoint principal - información de la API"""
    try:
        if not model_loaded or model is None:
            return jsonify({
                "error": "Modelo no disponible",
                "message": "El modelo no se pudo cargar correctamente"
            }), 500
        
        return jsonify({
            "message": "🌸 API de Clasificación Iris lista!",
            "modelo": "RandomForest Classifier",
            "accuracy": model_info.get('accuracy', 'N/A') if model_info else 'N/A',
            "features_requeridas": model_info.get('feature_names', []) if model_info else [],
            "clases_posibles": model_info.get('target_names', []) if model_info else [],
            "endpoints": {
                "/": "Información de la API",
                "/predict": "POST - Realizar predicción",
                "/health": "Estado de la API"
            },
            "ejemplo_request": {
                "url": "/predict",
                "method": "POST",
                "body": {"features": [5.1, 3.5, 1.4, 0.2]}
            }
        })
    except Exception as e:
        return jsonify({"error": f"Error interno: {str(e)}"}), 500

@app.route('/health')
def health():
    """Endpoint de salud"""
    return jsonify({
        "status": "healthy" if model_loaded and model is not None else "unhealthy",
        "model_loaded": model is not None,
        "model_info_loaded": model_info is not None
    })

@app.route('/predict', methods=['POST'])
def predict():
    """Endpoint para realizar predicciones"""
    
    if not model_loaded or model is None:
        return jsonify({"error": "Modelo no disponible"}), 500
    
    try:
        # Obtener datos del request
        data = request.get_json()
        
        if not data:
            return jsonify({"error": "No se proporcionaron datos JSON"}), 400
        
        if 'features' not in data:
            return jsonify({"error": "Se requiere la clave 'features' en el JSON"}), 400
        
        features = data['features']
        
        # Validar que sea una lista
        if not isinstance(features, list):
            return jsonify({"error": "Las features deben ser una lista"}), 400
        
        # Validar número de features
        expected_features = model_info.get('n_features', 4) if model_info else 4
        if len(features) != expected_features:
            return jsonify({
                "error": f"Se requieren exactamente {expected_features} features. Recibidas: {len(features)}",
                "features_requeridas": model_info.get('feature_names', []) if model_info else []
            }), 400
        
        # Validar que sean números
        try:
            features_array = np.array(features, dtype=float).reshape(1, -1)
        except ValueError:
            return jsonify({"error": "Todas las features deben ser números"}), 400
        
        # Realizar predicción
        prediction = model.predict(features_array)
        prediction_proba = model.predict_proba(features_array)
        
        # Preparar respuesta
        target_names = model_info.get('target_names', ['clase_0', 'clase_1', 'clase_2']) if model_info else ['clase_0', 'clase_1', 'clase_2']
        feature_names = model_info.get('feature_names', [f'feature_{i}' for i in range(len(features))]) if model_info else [f'feature_{i}' for i in range(len(features))]
        
        predicted_class = target_names[prediction[0]] if prediction[0] < len(target_names) else f"clase_{prediction[0]}"
        confidence = float(np.max(prediction_proba))
        
        probabilities = {}
        for i, class_name in enumerate(target_names):
            if i < len(prediction_proba[0]):
                probabilities[class_name] = float(prediction_proba[0][i])
        
        input_features = {}
        for i, feature_name in enumerate(feature_names):
            if i < len(features):
                input_features[feature_name] = features[i]
        
        response = {
            "prediction": predicted_class,
            "prediction_index": int(prediction[0]),
            "confidence": confidence,
            "probabilities": probabilities,
            "input_features": input_features
        }
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({"error": f"Error interno: {str(e)}"}), 500

@app.errorhandler(404)
def not_found(error):
    return jsonify({"error": "Endpoint no encontrado"}), 404

@app.errorhandler(405)
def method_not_allowed(error):
    return jsonify({"error": "Método no permitido"}), 405

@app.errorhandler(500)
def internal_error(error):
    return jsonify({"error": "Error interno del servidor"}), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print(f"🚀 Iniciando API en puerto {port}")
    print(f"📊 Estado del modelo: {'✅ Cargado' if model is not None else '❌ No cargado'}")
    
    # Detectar si estamos en Render
    is_render = os.environ.get('RENDER') == 'true'
    
    if is_render:
        print("🌐 Ejecutando en Render.com")
        # En Render, Gunicorn maneja la aplicación
        app.run(host='0.0.0.0', port=port, debug=False)
    else:
        print("🛠️ Ejecutando en desarrollo local")
        app.run(host='0.0.0.0', port=port, debug=True)
