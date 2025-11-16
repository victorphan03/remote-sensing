# Remote Sensing Urban Segmentation Platform

## Development Setup Guide

### Quick Start

1. **Clone and setup environment**
```bash
git clone <repository-url>
cd remote-sensing
cp .env.example .env
# Edit .env with your configuration
```

2. **Install dependencies**

Frontend:
```bash
cd frontend
npm install
```

Backend:
```bash
cd backend
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

ML Worker:
```bash
cd ml-worker
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

3. **Start development services**
```bash
# Using Docker (recommended)
./scripts/deploy.sh deploy-dev

# Or manually:
# Start database and Redis
docker compose -f docker-compose.dev.yml up -d postgres redis

# Start backend
cd backend && uvicorn main:app --reload

# Start frontend
cd frontend && npm start

# Start ML worker
cd ml-worker && celery -A worker worker --loglevel=info
```

### Production Deployment

1. **Setup environment**
```bash
# Edit .env with production values
cp .env.example .env
nano .env
```

2. **Deploy**
```bash
./scripts/deploy.sh check    # Check prerequisites
./scripts/deploy.sh build    # Build images
./scripts/deploy.sh deploy   # Deploy to production
```

### Services

After deployment, the following services will be available:

- **Frontend**: http://localhost:3000
- **Backend API**: http://localhost:8000
- **API Documentation**: http://localhost:8000/docs
- **Celery Monitor (Flower)**: http://localhost:5555
- **Database**: PostgreSQL on port 5432
- **Redis**: Redis on port 6379

### Environment Variables

Key environment variables to configure in `.env`:

```bash
# Database
DATABASE_URL=postgresql://username:password@localhost:5432/remote_sensing

# Google Cloud Storage
GOOGLE_CLOUD_PROJECT=your-gcs-project-id
GCS_BUCKET_NAME=your-remote-sensing-bucket
GOOGLE_APPLICATION_CREDENTIALS=path/to/service-account-key.json

# JWT Authentication
JWT_SECRET_KEY=your-super-secret-jwt-key-here

# Redis/Celery
REDIS_URL=redis://localhost:6379/0
CELERY_BROKER_URL=redis://localhost:6379/0

# Frontend
REACT_APP_API_URL=http://localhost:8000
```

### Management Commands

```bash
# Deployment
./scripts/deploy.sh deploy      # Production deployment
./scripts/deploy.sh deploy-dev  # Development deployment
./scripts/deploy.sh stop        # Stop services
./scripts/deploy.sh restart     # Restart services

# Monitoring
./scripts/deploy.sh logs         # View all logs
./scripts/deploy.sh logs backend # View backend logs

# Database
./scripts/deploy.sh backup      # Create database backup
./scripts/deploy.sh restore backup_file.sql  # Restore from backup

# Cleanup
./scripts/deploy.sh clean       # Remove all containers and volumes
```

### Architecture Overview

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   React App     │    │   FastAPI       │    │   ML Workers   │
│   (Frontend)    │◄──►│   (Backend)     │◄──►│   (PyTorch)     │
│                 │    │                 │    │                 │
│ - Image Display │    │ - Authentication│    │ - U-Net Models  │
│ - Mask Overlay  │    │ - Project Mgmt  │    │ - Training      │
│ - Training UI   │    │ - GCS Integration│    │ - Prediction    │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         │              ┌─────────────────┐             │
         │              │   PostgreSQL    │             │
         └──────────────►│   (Database)    │◄────────────┘
                        │                 │
                        │ - User Data     │
                        │ - Projects      │
                        │ - File Metadata │
                        └─────────────────┘
                                 │
                        ┌─────────────────┐
                        │      Redis      │
                        │ (Task Queue)    │
                        │                 │
                        │ - Celery Broker │
                        │ - Results Cache │
                        └─────────────────┘
                                 │
                        ┌─────────────────┐
                        │  Google Cloud   │
                        │    Storage      │
                        │                 │
                        │ - Images        │
                        │ - Masks         │
                        │ - Trained Models│
                        └─────────────────┘
```

### Development Workflow

1. **Frontend Development**
   - React components in `frontend/src/components/`
   - State management with Zustand in `frontend/src/stores/`
   - API calls in `frontend/src/services/`

2. **Backend Development**
   - API endpoints in `backend/app/api/`
   - Database models in `backend/app/models/`
   - Services in `backend/app/services/`

3. **ML Development**
   - Model definitions in `ml-worker/src/models/`
   - Training pipeline in `ml-worker/src/training/`
   - Celery tasks in `ml-worker/worker.py`

### Testing

```bash
# Frontend tests
cd frontend && npm test

# Backend tests
cd backend && python -m pytest

# ML Worker tests
cd ml-worker && python -m pytest
```

### GPU Support

For ML training with GPU support, uncomment the following in `docker-compose.yml`:

```yaml
ml-worker:
  runtime: nvidia
  environment:
    - NVIDIA_VISIBLE_DEVICES=all
```

### Troubleshooting

1. **Database connection issues**
   - Check PostgreSQL is running: `docker-compose ps postgres`
   - Verify connection string in `.env`

2. **Celery tasks not processing**
   - Check Redis is running: `docker-compose ps redis`
   - View worker logs: `./scripts/deploy.sh logs ml-worker`

3. **Frontend can't connect to backend**
   - Verify `REACT_APP_API_URL` in `.env`
   - Check backend is running: `curl http://localhost:8000/health`

4. **GCS access issues**
   - Verify service account key path
   - Check bucket permissions

### Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

### License

[Your License Here]