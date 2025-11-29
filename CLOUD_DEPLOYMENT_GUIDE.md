# ☁️ HYENA + BLIP CLOUD DEPLOYMENT GUIDE
# Deploy your Hyena image captioning to the cloud!

## 🚀 CLOUD PLATFORMS (BEST OPTIONS)

### 1. **HUGGING FACE SPACES** (RECOMMENDED - FREE!)
```bash
# 1. Create account at huggingface.co/spaces
# 2. Create new Space (Gradio/Streamlit)
# 3. Upload your files:
#    - cloud_deployment.py
#    - templates/index.html
#    - models/captioner.py
#    - cloud_requirements.txt
# 4. Your app will be live at: username-spacename.hf.space
```

**Benefits:**
- ✅ FREE GPU access
- ✅ Perfect for ML models
- ✅ Easy deployment
- ✅ Great for professor demos

### 2. **RENDER** (EASY + RELIABLE)
```bash
# 1. Sign up at render.com
# 2. Connect your GitHub repo
# 3. Create Web Service:
#    - Environment: Python 3
#    - Build Command: pip install -r cloud_requirements.txt
#    - Start Command: gunicorn cloud_deployment:app
# 4. Deploy!
```

**Benefits:**
- ✅ Free tier available
- ✅ Automatic deploys from GitHub
- ✅ HTTPS included
- ✅ Easy scaling

### 3. **RAILWAY** (MODERN + FAST)
```bash
# 1. Sign up at railway.app
# 2. Deploy from GitHub
# 3. Railway auto-detects Python
# 4. Add environment variables if needed
```

**Benefits:**
- ✅ $5/month for good resources
- ✅ Very fast deployment
- ✅ Great developer experience

### 4. **GOOGLE CLOUD RUN** (PROFESSIONAL)
```bash
# 1. Create Dockerfile (see below)
# 2. Build and push to Container Registry
# 3. Deploy to Cloud Run
# 4. Get HTTPS URL automatically
```

## 🐳 DOCKER DEPLOYMENT

### Dockerfile:
```dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY cloud_requirements.txt .
RUN pip install --no-cache-dir -r cloud_requirements.txt

COPY . .

EXPOSE 5000
CMD ["gunicorn", "cloud_deployment:app", "--bind", "0.0.0.0:5000"]
```

### Build and run:
```bash
docker build -t hyena-captioner .
docker run -p 5000:5000 hyena-captioner
```

## ⚡ QUICK DEPLOYMENT STEPS

### FASTEST: Hugging Face Spaces
1. Go to: https://huggingface.co/spaces
2. Click "Create new Space"
3. Choose "Gradio" or "Static"
4. Upload your files
5. Share URL with professors!

### MOST RELIABLE: Render
1. Push code to GitHub
2. Connect Render to your repo
3. Deploy automatically
4. Get permanent URL

## 🔧 CLOUD OPTIMIZATIONS INCLUDED

✅ **Memory Efficient**: Half precision on GPU
✅ **Size Limits**: 10MB max file size
✅ **Image Compression**: Auto-resize large images
✅ **Error Handling**: Proper cloud error responses
✅ **Health Checks**: `/health` endpoint for monitoring
✅ **Logging**: Cloud-friendly logging

## 🎓 FOR YOUR PRESENTATION

**Live Demo URL Examples:**
- Hugging Face: `https://your-username-hyena-captioner.hf.space`
- Render: `https://hyena-captioner.onrender.com`
- Railway: `https://hyena-captioner-production.up.railway.app`

**Show Professors:**
1. 🌐 Live web interface
2. 🔌 API endpoints they can test
3. 🏗️ Architecture info at `/architecture`
4. 💊 Health status at `/health`

## 💡 PRO TIPS

1. **Upload your trained model**: Include `premium_best_model.pt` in deployment
2. **Demo images**: Prepare good test images for live demo
3. **Backup plan**: Keep local version running just in case
4. **Performance**: Test with different image sizes
5. **Monitoring**: Check health endpoint regularly

## 🚀 READY TO DEPLOY?

Choose your platform and follow the steps above!

**Recommended for beginners**: Hugging Face Spaces
**Recommended for production**: Render or Railway
**Recommended for enterprise**: Google Cloud Run

Your professors will be impressed with a live, working demo! 🏆