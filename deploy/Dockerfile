# Kiva stall predictor: API + dashboard for the deployed gradient-boosting model.
# Build from the repo folder:   docker build -f deploy/Dockerfile -t kiva-stall-api:1.0 .
FROM python:3.12-slim

WORKDIR /app
COPY deploy/requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# The shared kit (feature encoding) and the deployment code + trained model.
COPY kit/ kit/
COPY deploy/__init__.py deploy/gbdt.py deploy/app.py deploy/model.pkl deploy/
COPY deploy/static/ deploy/static/

# Run as a normal user, not root (and let that user read the app files)
RUN chmod -R a+rX /app && useradd --create-home appuser
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import os, urllib.request; urllib.request.urlopen('http://localhost:%s/health' % os.environ.get('PORT', '8000'))"
# Port 8000 locally and on Kubernetes; hosts such as Render set $PORT themselves.
CMD ["sh", "-c", "exec uvicorn deploy.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
