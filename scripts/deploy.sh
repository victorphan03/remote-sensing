#!/bin/bash

# Remote Sensing Platform Deployment Script

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Logging function
log() {
    echo -e "${GREEN}[$(date +'%Y-%m-%d %H:%M:%S')] $1${NC}"
}

warn() {
    echo -e "${YELLOW}[$(date +'%Y-%m-%d %H:%M:%S')] WARNING: $1${NC}"
}

error() {
    echo -e "${RED}[$(date +'%Y-%m-%d %H:%M:%S')] ERROR: $1${NC}"
}

# Check prerequisites
check_prerequisites() {
    log "Checking prerequisites..."
    
    if ! command -v docker &> /dev/null; then
        error "Docker is not installed. Please install Docker first."
        exit 1
    fi
    
    if ! docker compose version &> /dev/null; then
        error "Docker Compose is not available. Please install Docker Compose first."
        exit 1
    fi
    
    # Check if .env file exists
    if [ ! -f .env ]; then
        warn ".env file not found. Creating from template..."
        if [ -f .env.example ]; then
            cp .env.example .env
            warn "Please edit .env file with your configuration before proceeding."
            exit 1
        else
            error ".env.example file not found. Please create .env file manually."
            exit 1
        fi
    fi
    
    log "Prerequisites check completed."
}

# Build images
build_images() {
    log "Building Docker images..."
    
    docker compose build --no-cache
    
    log "Docker images built successfully."
}

# Setup database
setup_database() {
    log "Setting up database..."
    
    # Start only database service first
    docker compose up -d postgres redis
    
    # Wait for database to be ready
    log "Waiting for database to be ready..."
    sleep 10
    
    # Run database migrations (if you have Alembic set up)
    # docker compose exec backend alembic upgrade head
    
    log "Database setup completed."
}

# Deploy application
deploy() {
    local environment=${1:-"production"}
    
    log "Deploying application in $environment mode..."
    
    if [ "$environment" = "development" ]; then
        docker compose -f docker-compose.dev.yml up -d
    else
        docker compose up -d
    fi
    
    # Wait for services to be ready
    log "Waiting for services to start..."
    sleep 30
    
    # Check service health
    check_services
    
    log "Application deployed successfully!"
    log "Frontend: http://localhost:3000"
    log "Backend API: http://localhost:8000"
    log "API Docs: http://localhost:8000/docs"
    log "Flower (Celery Monitor): http://localhost:5555"
}

# Check service health
check_services() {
    log "Checking service health..."
    
    # Check backend health
    if curl -f http://localhost:8000/health &> /dev/null; then
        log "Backend service is healthy"
    else
        warn "Backend service may not be ready yet"
    fi
    
    # Check if frontend is accessible
    if curl -f http://localhost:3000 &> /dev/null; then
        log "Frontend service is accessible"
    else
        warn "Frontend service may not be ready yet"
    fi
}

# Stop application
stop() {
    log "Stopping application..."
    docker compose down
    log "Application stopped."
}

# Clean up (remove volumes)
clean() {
    log "Cleaning up..."
    docker compose down -v
    docker system prune -f
    log "Cleanup completed."
}

# Show logs
logs() {
    local service=${1:-""}
    
    if [ -n "$service" ]; then
        docker compose logs -f "$service"
    else
        docker compose logs -f
    fi
}

# Backup database
backup() {
    local backup_file="backup_$(date +%Y%m%d_%H%M%S).sql"
    
    log "Creating database backup: $backup_file"
    
    docker compose exec postgres pg_dump -U postgres remote_sensing > "$backup_file"
    
    log "Database backup created: $backup_file"
}

# Restore database
restore() {
    local backup_file=$1
    
    if [ -z "$backup_file" ]; then
        error "Please specify backup file to restore"
        exit 1
    fi
    
    if [ ! -f "$backup_file" ]; then
        error "Backup file not found: $backup_file"
        exit 1
    fi
    
    log "Restoring database from: $backup_file"
    
    docker compose exec -T postgres psql -U postgres -d remote_sensing < "$backup_file"
    
    log "Database restored from: $backup_file"
}

# Show help
show_help() {
    echo "Remote Sensing Platform Deployment Script"
    echo ""
    echo "Usage: $0 [COMMAND] [OPTIONS]"
    echo ""
    echo "Commands:"
    echo "  check       Check prerequisites"
    echo "  build       Build Docker images"
    echo "  deploy      Deploy application (default: production)"
    echo "  deploy-dev  Deploy in development mode"
    echo "  stop        Stop application"
    echo "  restart     Restart application"
    echo "  logs        Show logs [service]"
    echo "  clean       Clean up (remove volumes)"
    echo "  backup      Create database backup"
    echo "  restore     Restore database from backup file"
    echo "  help        Show this help message"
    echo ""
    echo "Examples:"
    echo "  $0 check"
    echo "  $0 build"
    echo "  $0 deploy"
    echo "  $0 deploy-dev"
    echo "  $0 logs backend"
    echo "  $0 backup"
    echo "  $0 restore backup_20231115_120000.sql"
}

# Main script logic
case "$1" in
    check)
        check_prerequisites
        ;;
    build)
        check_prerequisites
        build_images
        ;;
    deploy)
        check_prerequisites
        build_images
        setup_database
        deploy "production"
        ;;
    deploy-dev)
        check_prerequisites
        build_images
        setup_database
        deploy "development"
        ;;
    stop)
        stop
        ;;
    restart)
        stop
        sleep 5
        deploy "production"
        ;;
    logs)
        logs "$2"
        ;;
    clean)
        clean
        ;;
    backup)
        backup
        ;;
    restore)
        restore "$2"
        ;;
    help|--help|-h)
        show_help
        ;;
    *)
        error "Unknown command: $1"
        show_help
        exit 1
        ;;
esac