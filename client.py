"""
Sample client script to demonstrate API usage.
This script shows how to call the prediction endpoint with feature vectors.
"""
import requests
import json
import sys

API_URL = "http://localhost:8000"


def test_health():
    """Test the health check endpoint"""
    print("Testing health check endpoint...")
    try:
        response = requests.get(f"{API_URL}/health")
        response.raise_for_status()
        print(f"✓ Health check passed: {response.json()}")
        return True
    except requests.exceptions.RequestException as e:
        print(f"✗ Health check failed: {e}")
        return False


def test_model_info():
    """Get model information"""
    print("\nGetting model info...")
    try:
        response = requests.get(f"{API_URL}/model/info")
        response.raise_for_status()
        info = response.json()
        print(f"✓ Model Info: {json.dumps(info, indent=2)}")
        return info
    except requests.exceptions.RequestException as e:
        print(f"✗ Failed to get model info: {e}")
        return None


def predict(features):
    """
    Make a prediction request
    
    Args:
        features: List of feature values
        
    Returns:
        Prediction response dictionary
    """
    print(f"\nMaking prediction with features: {features}")
    try:
        payload = {"features": features}
        response = requests.post(
            f"{API_URL}/predict",
            json=payload,
            headers={"Content-Type": "application/json"}
        )
        response.raise_for_status()
        result = response.json()
        print(f"✓ Prediction successful:")
        print(f"  Prediction: {result['prediction']}")
        if result.get('probabilities'):
            print(f"  Probabilities: {result['probabilities']}")
        return result
    except requests.exceptions.RequestException as e:
        print(f"✗ Prediction failed: {e}")
        if hasattr(e.response, 'text'):
            print(f"  Error details: {e.response.text}")
        return None


def main():
    """Main function demonstrating API usage"""
    print("=" * 50)
    print("ML Model Serving API - Client Demo")
    print("=" * 50)
    
    # Test health
    if not test_health():
        print("\n❌ API is not healthy. Please ensure the server is running.")
        sys.exit(1)
    
    # Get model info
    model_info = test_model_info()
    if model_info:
        n_features = model_info.get('n_features', 10)
        print(f"\nModel expects {n_features} features")
    
    # Example predictions
    print("\n" + "=" * 50)
    print("Example Predictions")
    print("=" * 50)
    
    # Example 1: Sample feature vector (10 features for the default model)
    example_features_1 = [0.5, -0.3, 1.2, 0.8, -0.5, 0.3, -0.9, 1.1, 0.2, -0.4]
    predict(example_features_1)
    
    # Example 2: Another feature vector
    example_features_2 = [-1.0, 2.0, -0.5, 1.5, -1.2, 0.8, -0.3, 1.8, -0.7, 0.5]
    predict(example_features_2)
    
    # Example 3: Custom features from command line
    if len(sys.argv) > 1:
        try:
            custom_features = [float(x) for x in sys.argv[1:]]
            print("\n" + "=" * 50)
            print("Custom Prediction")
            print("=" * 50)
            predict(custom_features)
        except ValueError:
            print("\n⚠ Invalid feature values. Please provide numeric values.")
    
    print("\n" + "=" * 50)
    print("Demo completed!")
    print("=" * 50)


if __name__ == "__main__":
    main()

