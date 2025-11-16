# Remote Sensing Urban Segmentation Platform

A comprehensive platform for remote sensing image analysis and urban segmentation using AI/ML.

## Architecture

### 🖥️ Frontend (React)
- **Location**: `./frontend/`
- **Framework**: React with TypeScript
- **Features**: 
  - Remote sensing image display
  - Urban mask overlay visualization
  - Training control interface
  - Model prediction results

### ⚙️ Backend (FastAPI)
- **Location**: `./backend/`
- **Framework**: Python FastAPI
- **Features**:
  - RESTful APIs for project management
  - User authentication and authorization
  - Google Cloud Storage integration
  - Signed URL generation for secure file access
  - Celery task queue management

### 🗃️ Data Storage
- **Images & Labels**: Google Cloud Storage (GCS)
- **Metadata**: PostgreSQL database
- **Cache/Queue**: Redis (for Celery)

### 🧠 ML Pipeline
- **Location**: `./ml-worker/`
- **Framework**: PyTorch
- **Model**: U-Net for semantic segmentation
- **Queue**: Celery workers for async training
- **Infrastructure**: GPU-enabled compute instances

## Quick Start

### Prerequisites
- Node.js 18+ and npm/yarn
- Python 3.9+
- Docker and Docker Compose
- Google Cloud SDK (for GCS access)
- PostgreSQL
- Redis

### Development Setup

1. **Clone and setup environment**
```bash
git clone <repository-url>
cd remote-sensing
cp .env.example .env
# Edit .env with your configuration
```

2. **Backend Setup**
```bash
cd backend
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

3. **Frontend Setup**
```bash
cd frontend
npm install
```

4. **Start Services**
```bash
# Start with Docker Compose
docker-compose up -d

# Or start individually:
# Backend
cd backend && uvicorn main:app --reload

# Frontend
cd frontend && npm start

# ML Worker
cd ml-worker && celery -A worker worker --loglevel=info
```

## API Documentation

Once the backend is running, visit:
- API Documentation: http://localhost:8000/docs
- Alternative docs: http://localhost:8000/redoc

## Project Structure

```
remote-sensing/
├── frontend/           # React TypeScript application
├── backend/           # FastAPI Python backend
├── ml-worker/         # PyTorch ML training workers
├── docker/           # Docker configurations
├── docs/             # Documentation
└── scripts/          # Deployment and utility scripts
```

## Environment Variables

See `.env.example` for required configuration variables:
- Google Cloud Storage credentials
- PostgreSQL database connection
- Redis connection for Celery
- JWT secrets for authentication

## Deployment

### Development
```bash
docker-compose -f docker-compose.dev.yml up
```

### Production
```bash
docker-compose -f docker-compose.prod.yml up
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## License

[Your License Here]