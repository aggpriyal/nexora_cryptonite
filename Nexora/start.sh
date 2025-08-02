#!/bin/bash

# Startup script for Nexora Django application
# This script helps prevent worker timeout issues during deployment

echo "🚀 Starting Nexora application..."

# Set environment variables
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
export DJANGO_SETTINGS_MODULE=app.settings

# Run database migrations
echo "📊 Running database migrations..."
python manage.py migrate --noinput

# Collect static files
echo "📁 Collecting static files..."
python manage.py collectstatic --noinput

# Start the application with Gunicorn
echo "🌐 Starting Gunicorn server..."
exec gunicorn \
    --config gunicorn.conf.py \
    --timeout 120 \
    --workers 2 \
    --worker-class sync \
    --max-requests 1000 \
    --max-requests-jitter 100 \
    --preload \
    app.wsgi:application 