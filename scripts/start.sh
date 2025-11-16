#!/bin/bash

# Script khởi động dự án Remote Sensing Platform

echo "🚀 Khởi động Remote Sensing Platform..."
echo ""

# Kiểm tra dependencies
check_dependencies() {
    echo "📋 Kiểm tra dependencies..."
    
    if ! command -v node &> /dev/null; then
        echo "❌ Node.js chưa được cài đặt"
        exit 1
    fi
    
    if ! command -v npm &> /dev/null; then
        echo "❌ npm chưa được cài đặt"
        exit 1
    fi
    
    if ! command -v python &> /dev/null; then
        echo "❌ Python chưa được cài đặt"
        exit 1
    fi
    
    echo "✅ Dependencies đã sẵn sàng"
}

# Khởi động backend
start_backend() {
    echo ""
    echo "🔧 Khởi động Mock API Backend..."
    cd /home/x79/remote-sensing
    
    # Kiểm tra nếu FastAPI đã được cài
    if ! pip show fastapi &> /dev/null; then
        echo "📦 Cài đặt FastAPI..."
        pip install fastapi uvicorn
    fi
    
    echo "▶️  Starting API server at http://localhost:8000..."
    python mock_api.py &
    
    # Lưu PID để có thể stop sau
    echo $! > api.pid
    sleep 3
    
    # Test API
    if curl -s http://localhost:8000/health &> /dev/null; then
        echo "✅ API server đã khởi động thành công!"
        echo "📖 API Documentation: http://localhost:8000/docs"
    else
        echo "❌ API server khởi động thất bại"
        exit 1
    fi
}

# Khởi động frontend
start_frontend() {
    echo ""
    echo "🎨 Khởi động React Frontend..."
    cd /home/x79/remote-sensing/frontend
    
    # Kiểm tra node_modules
    if [ ! -d "node_modules" ]; then
        echo "📦 Cài đặt npm dependencies..."
        npm install
    fi
    
    echo "▶️  Starting frontend at http://localhost:3000..."
    npm start &
    
    # Lưu PID
    echo $! > ../frontend.pid
    sleep 5
    
    echo "✅ Frontend đã khởi động!"
}

# Hiển thị thông tin
show_info() {
    echo ""
    echo "🎉 Platform đã khởi động thành công!"
    echo ""
    echo "📱 Frontend:     http://localhost:3000"
    echo "🔧 Backend API:  http://localhost:8000"
    echo "📖 API Docs:     http://localhost:8000/docs"
    echo ""
    echo "👤 Demo Login:"
    echo "   Email:    admin@example.com"
    echo "   Password: password"
    echo ""
    echo "🛑 Để dừng platform, chạy: ./scripts/stop.sh"
}

# Stop function
stop_platform() {
    echo "🛑 Đang dừng platform..."
    
    if [ -f "api.pid" ]; then
        kill $(cat api.pid) 2>/dev/null
        rm api.pid
        echo "✅ API server đã dừng"
    fi
    
    if [ -f "frontend.pid" ]; then
        kill $(cat frontend.pid) 2>/dev/null
        rm frontend.pid
        echo "✅ Frontend server đã dừng"
    fi
    
    # Kill any remaining processes
    pkill -f "python mock_api.py" 2>/dev/null
    pkill -f "npm start" 2>/dev/null
    
    echo "🏁 Platform đã dừng hoàn toàn"
}

# Main logic
case "$1" in
    start)
        check_dependencies
        start_backend
        start_frontend
        show_info
        ;;
    stop)
        stop_platform
        ;;
    restart)
        stop_platform
        sleep 2
        check_dependencies
        start_backend
        start_frontend
        show_info
        ;;
    status)
        echo "🔍 Checking platform status..."
        if curl -s http://localhost:8000/health &> /dev/null; then
            echo "✅ API: Running"
        else
            echo "❌ API: Not running"
        fi
        
        if curl -s http://localhost:3000 &> /dev/null; then
            echo "✅ Frontend: Running"
        else
            echo "❌ Frontend: Not running"
        fi
        ;;
    *)
        echo "Remote Sensing Platform Control Script"
        echo ""
        echo "Usage: $0 [command]"
        echo ""
        echo "Commands:"
        echo "  start     Khởi động platform"
        echo "  stop      Dừng platform"
        echo "  restart   Khởi động lại platform"
        echo "  status    Kiểm tra trạng thái platform"
        echo ""
        echo "Examples:"
        echo "  $0 start"
        echo "  $0 stop"
        echo "  $0 status"
        ;;
esac