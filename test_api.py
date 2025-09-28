
import requests
import json
import time
import os

# URL base de la API - cambiar por tu URL de Render
RENDER_URL = os.environ.get('API_URL', 'https://tu-app.onrender.com')
LOCAL_URL = "http://localhost:5000"

# Detectar si estamos probando local o Render
def get_base_url():
    """Determinar la URL base a usar"""
    if len(sys.argv) > 1 and sys.argv[1] == '--render':
        return RENDER_URL
    return LOCAL_URL

import sys
BASE_URL = get_base_url()

def test_api():
    """Función para probar la API"""
    
    print("🧪 INICIANDO PRUEBAS DE LA API")
    print(f"🌐 URL Base: {BASE_URL}")
    print("=" * 50)
    
    # Esperar si es Render (cold start)
    if 'onrender.com' in BASE_URL:
        print("⏳ Esperando cold start de Render (30s)...")
        time.sleep(30)
    
    # Test 1: Endpoint principal
    print("\n1️⃣ Probando endpoint principal (/)...")
    try:
        response = requests.get(f"{BASE_URL}/", timeout=60)
        print(f"Status: {response.status_code}")
        if response.status_code == 200:
            print(f"Response: {json.dumps(response.json(), indent=2)}")
        else:
            print(f"Error Response: {response.text}")
    except Exception as e:
        print(f"❌ Error: {e}")
    
    # Test 2: Health check
    print("\n2️⃣ Probando health check (/health)...")
    try:
        response = requests.get(f"{BASE_URL}/health", timeout=30)
        print(f"Status: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2)}")
    except Exception as e:
        print(f"❌ Error: {e}")
    
    # Test 3: Predicciones válidas
    test_cases = [
        {
            "name": "Iris Setosa",
            "features": [5.1, 3.5, 1.4, 0.2]
        },
        {
            "name": "Iris Versicolor", 
            "features": [6.2, 2.8, 4.8, 1.8]
        },
        {
            "name": "Iris Virginica",
            "features": [7.2, 3.6, 6.1, 2.5]
        }
    ]
    
    for i, test_case in enumerate(test_cases, 3):
        print(f"\n{i}️⃣ Probando predicción - {test_case['name']}...")
        try:
            payload = {"features": test_case['features']}
            response = requests.post(f"{BASE_URL}/predict", 
                                   json=payload,
                                   headers={'Content-Type': 'application/json'},
                                   timeout=30)
            print(f"Status: {response.status_code}")
            print(f"Payload: {json.dumps(payload, indent=2)}")
            if response.status_code == 200:
                print(f"Response: {json.dumps(response.json(), indent=2)}")
            else:
                print(f"Error Response: {response.text}")
        except Exception as e:
            print(f"❌ Error: {e}")
    
    # Test 4: Casos de error
    print("\n6️⃣ Probando casos de error...")
    
    error_cases = [
        {
            "name": "Sin features",
            "payload": {"data": [1, 2, 3, 4]}
        },
        {
            "name": "Features incorrectas (pocas)",
            "payload": {"features": [1, 2]}
        },
        {
            "name": "Features no numéricas",
            "payload": {"features": ["a", "b", "c", "d"]}
        }
    ]
    
    for error_case in error_cases:
        print(f"\n   🔴 {error_case['name']}...")
        try:
            response = requests.post(f"{BASE_URL}/predict", 
                                   json=error_case['payload'],
                                   headers={'Content-Type': 'application/json'},
                                   timeout=30)
            print(f"   Status: {response.status_code}")
            print(f"   Response: {json.dumps(response.json(), indent=2)}")
        except Exception as e:
            print(f"   ❌ Error: {e}")
    
    print("\n✅ PRUEBAS COMPLETADAS")

# Para usar con curl (ejemplos)
def generate_curl_examples():
    """Generar ejemplos de curl para probar la API"""
    
    curl_examples = f"""
# EJEMPLOS DE CURL PARA PROBAR LA API EN RENDER
# =============================================

# 1. Endpoint principal
curl -X GET {BASE_URL}/

# 2. Health check
curl -X GET {BASE_URL}/health

# 3. Predicción válida - Iris Setosa
curl -X POST {BASE_URL}/predict \
  -H "Content-Type: application/json" \
  -d '{{"features": [5.1, 3.5, 1.4, 0.2]}}'

# 4. Predicción válida - Iris Versicolor
curl -X POST {BASE_URL}/predict \
  -H "Content-Type: application/json" \
  -d '{{"features": [6.2, 2.8, 4.8, 1.8]}}'

# 5. Predicción válida - Iris Virginica
curl -X POST {BASE_URL}/predict \
  -H "Content-Type: application/json" \
  -d '{{"features": [7.2, 3.6, 6.1, 2.5]}}'

# 6. Error - features insuficientes
curl -X POST {BASE_URL}/predict \
  -H "Content-Type: application/json" \
  -d '{{"features": [5.1, 3.5]}}'

# NOTA: Reemplaza {BASE_URL} con tu URL de Render:
# https://tu-app-name.onrender.com
"""
    
    print(curl_examples)
    return curl_examples

if __name__ == "__main__":
    if '--help' in sys.argv:
        print("""
Uso:
  python test_api.py           # Probar API local
  python test_api.py --render  # Probar API en Render
        """)
        sys.exit(0)
    
    print("Esperando 5 segundos para que la API esté lista...")
    time.sleep(5)
    test_api()
    print("\n" + "="*50)
    generate_curl_examples()
