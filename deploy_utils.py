#!/usr/bin/env python3
"""
🔧 DEPLOYMENT UTILITIES
Helper functions and scripts for deploying Hyena captioning system
"""

import os
import sys
import subprocess
import requests
import time
from PIL import Image
import base64
import io

def check_deployment_ready():
    """Check if deployment environment is ready"""
    print("🔍 Checking deployment readiness...")
    
    issues = []
    
    # Check Python version
    if sys.version_info < (3, 8):
        issues.append("❌ Python 3.8+ required")
    else:
        print("✅ Python version OK")
    
    # Check required files
    required_files = [
        "premium_best_model.pt",
        "models/captioner.py",
        "templates/index.html",
        "utils.py"
    ]
    
    for file in required_files:
        if os.path.exists(file):
            print(f"✅ {file} found")
        else:
            issues.append(f"❌ Missing: {file}")
    
    # Check imports
    try:
        import torch
        print(f"✅ PyTorch {torch.__version__}")
    except ImportError:
        issues.append("❌ PyTorch not installed")
    
    try:
        import flask
        print(f"✅ Flask {flask.__version__}")
    except ImportError:
        issues.append("❌ Flask not installed")
    
    try:
        import transformers
        print(f"✅ Transformers {transformers.__version__}")
    except ImportError:
        issues.append("❌ Transformers not installed")
    
    if issues:
        print("\n🚨 DEPLOYMENT ISSUES FOUND:")
        for issue in issues:
            print(f"   {issue}")
        return False
    else:
        print("\n🎉 DEPLOYMENT READY!")
        return True

def test_model_loading():
    """Test if the model loads correctly"""
    print("\n🧪 Testing model loading...")
    try:
        from models.captioner import VisionEncoderViT, HyenaCaptioner
        from transformers import BertTokenizerFast
        import torch
        
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Initialize components
        tokenizer = BertTokenizerFast.from_pretrained("bert-base-uncased")
        encoder = VisionEncoderViT(pretrained=True, proj_dim=512)
        decoder = HyenaCaptioner(
            vocab_size=tokenizer.vocab_size,
            d_model=512,
            n_layers=10,
            hyena_kernel=9,
            pad_token_id=tokenizer.pad_token_id
        )
        
        # Test model loading
        if os.path.exists("premium_best_model.pt"):
            checkpoint = torch.load("premium_best_model.pt", map_location=device)
            print("✅ Model checkpoint loaded successfully")
            print(f"📊 Epoch: {checkpoint.get('epoch', 'unknown')}")
            print(f"📈 Loss: {checkpoint.get('loss', 'unknown')}")
            return True
        else:
            print("❌ premium_best_model.pt not found")
            return False
            
    except Exception as e:
        print(f"❌ Model loading failed: {e}")
        return False

def test_server(port=5000, timeout=30):
    """Test if the server is running and responsive"""
    print(f"\n🌐 Testing server on port {port}...")
    
    base_url = f"http://localhost:{port}"
    
    # Wait for server to start
    for i in range(timeout):
        try:
            response = requests.get(f"{base_url}/api/health", timeout=5)
            if response.status_code == 200:
                print("✅ Server is responding")
                
                # Test health endpoint
                health_data = response.json()
                print(f"📊 Health: {health_data}")
                
                # Test model info endpoint
                model_response = requests.get(f"{base_url}/api/model-info", timeout=5)
                if model_response.status_code == 200:
                    model_data = model_response.json()
                    print(f"🧠 Model Info: {model_data}")
                
                return True
        except requests.exceptions.RequestException:
            if i == 0:
                print("⏳ Waiting for server to start...")
            time.sleep(1)
    
    print("❌ Server not responding")
    return False

def create_test_image():
    """Create a test image for API testing"""
    print("🎨 Creating test image...")
    try:
        # Create a simple test image
        img = Image.new('RGB', (224, 224), color=(73, 109, 137))
        
        # Save as file
        test_path = "test_image.jpg"
        img.save(test_path)
        
        # Convert to base64
        buffer = io.BytesIO()
        img.save(buffer, format='JPEG')
        img_str = base64.b64encode(buffer.getvalue()).decode()
        img_b64 = f"data:image/jpeg;base64,{img_str}"
        
        print(f"✅ Test image created: {test_path}")
        return test_path, img_b64
    
    except Exception as e:
        print(f"❌ Failed to create test image: {e}")
        return None, None

def test_api_caption(port=5000):
    """Test the caption API endpoint"""
    print("\n🔌 Testing caption API...")
    
    # Create test image
    test_path, img_b64 = create_test_image()
    if not test_path:
        return False
    
    base_url = f"http://localhost:{port}"
    
    try:
        # Test file upload
        with open(test_path, 'rb') as f:
            files = {'image': f}
            response = requests.post(f"{base_url}/api/caption", files=files, timeout=30)
        
        if response.status_code == 200:
            result = response.json()
            print(f"✅ API Response: {result['caption']}")
            return True
        else:
            print(f"❌ API Error: {response.status_code} - {response.text}")
            return False
    
    except Exception as e:
        print(f"❌ API Test failed: {e}")
        return False
    
    finally:
        # Clean up
        if os.path.exists(test_path):
            os.remove(test_path)

def deployment_checklist():
    """Run complete deployment checklist"""
    print("🚀 HYENA DEPLOYMENT CHECKLIST")
    print("="*50)
    
    checks = [
        ("Environment Ready", check_deployment_ready),
        ("Model Loading", test_model_loading),
    ]
    
    results = {}
    for name, check_func in checks:
        print(f"\n🔍 {name}...")
        results[name] = check_func()
    
    print("\n📋 DEPLOYMENT CHECKLIST RESULTS:")
    print("="*40)
    for name, result in results.items():
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status} {name}")
    
    all_passed = all(results.values())
    
    if all_passed:
        print("\n🎉 ALL CHECKS PASSED - READY FOR DEPLOYMENT!")
        print("\n🚀 To start the server, run:")
        print("   python deploy_server.py")
    else:
        print("\n⚠️ SOME CHECKS FAILED - FIX ISSUES BEFORE DEPLOYMENT")
    
    return all_passed

if __name__ == "__main__":
    if len(sys.argv) > 1:
        command = sys.argv[1]
        
        if command == "check":
            deployment_checklist()
        elif command == "test-server":
            port = int(sys.argv[2]) if len(sys.argv) > 2 else 5000
            test_server(port)
        elif command == "test-api":
            port = int(sys.argv[2]) if len(sys.argv) > 2 else 5000
            test_api_caption(port)
        else:
            print("Usage: python deploy_utils.py [check|test-server|test-api] [port]")
    else:
        deployment_checklist()