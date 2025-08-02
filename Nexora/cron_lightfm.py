#!/usr/bin/env python
"""
Cron job script for automated LightFM updates.
This script can be run via cron to keep the LightFM model updated.

Example cron job (run every 6 hours):
0 */6 * * * /path/to/python /path/to/cron_lightfm.py

Example cron job (run daily at 2 AM):
0 2 * * * /path/to/python /path/to/cron_lightfm.py
"""

import os
import sys
import django
import logging
from datetime import datetime

# Add the project directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Setup Django
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'app.settings')
django.setup()

from django.core.management import call_command
from django.utils import timezone
from main.models import Project, ProjectView, Investment, Recommendation

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('lightfm_cron.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)


def main():
    """Main cron job function"""
    start_time = timezone.now()
    logger.info("🚀 Starting LightFM cron job...")
    
    try:
        # Get current statistics
        user_count = User.objects.count()
        project_count = Project.objects.count()
        view_count = ProjectView.objects.count()
        investment_count = Investment.objects.count()
        recommendation_count = Recommendation.objects.count()
        
        logger.info(f"📊 Current Statistics:")
        logger.info(f"   - Users: {user_count}")
        logger.info(f"   - Projects: {project_count}")
        logger.info(f"   - Views: {view_count}")
        logger.info(f"   - Investments: {investment_count}")
        logger.info(f"   - Stored Recommendations: {recommendation_count}")
        
        # Run the real-time update command
        logger.info("🔄 Running LightFM real-time update...")
        call_command('update_lightfm_realtime', 
                    update_recommendations=True,
                    check_interval=24,
                    min_new_interactions=5)
        
        # Get updated statistics
        new_recommendation_count = Recommendation.objects.count()
        logger.info(f"📈 Updated Statistics:")
        logger.info(f"   - New Recommendations: {new_recommendation_count - recommendation_count}")
        logger.info(f"   - Total Recommendations: {new_recommendation_count}")
        
        # Calculate execution time
        execution_time = timezone.now() - start_time
        logger.info(f"⏱️ Execution time: {execution_time.total_seconds():.2f} seconds")
        
        logger.info("✅ LightFM cron job completed successfully!")
        
    except Exception as e:
        logger.error(f"❌ Error in LightFM cron job: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main() 