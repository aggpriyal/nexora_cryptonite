"""
Django management command for real-time LightFM updates.
This command can be run via cron or Celery to keep the model updated.
"""

import logging
from django.core.management.base import BaseCommand, CommandError
from django.contrib.auth.models import User
from django.db.models import Q
from django.utils import timezone
from datetime import timedelta
from main.ml.lightfm_recommender import (
    initialize_lightfm_recommender,
    recommender,
    update_lightfm_recommendations_for_user,
    retrain_lightfm_model
)
from main.models import Project, ProjectView, Investment, Recommendation
import time

logger = logging.getLogger(__name__)


class Command(BaseCommand):
    help = 'Update LightFM model and recommendations in real-time'

    def add_arguments(self, parser):
        parser.add_argument(
            '--force-retrain',
            action='store_true',
            help='Force retrain the model even if no new data',
        )
        parser.add_argument(
            '--update-recommendations',
            action='store_true',
            help='Update recommendations for all users',
        )
        parser.add_argument(
            '--check-interval',
            type=int,
            default=24,
            help='Hours since last update to trigger retraining (default: 24)',
        )
        parser.add_argument(
            '--min-new-interactions',
            type=int,
            default=5,
            help='Minimum new interactions to trigger retraining (default: 5)',
        )

    def handle(self, *args, **options):
        try:
            self.stdout.write("🔄 Starting LightFM Real-time Update...")
            
            # Check if we need to retrain
            should_retrain = self._should_retrain(options)
            
            if should_retrain:
                self.stdout.write("🔄 New data detected, retraining model...")
                
                # Retrain the model
                if retrain_lightfm_model():
                    self.stdout.write(
                        self.style.SUCCESS("✅ Model retrained successfully")
                    )
                    
                    # Update recommendations for all users
                    if options['update_recommendations']:
                        self._update_all_recommendations()
                else:
                    raise CommandError("❌ Failed to retrain model")
            else:
                self.stdout.write("ℹ️ No significant new data, skipping retrain")
                
                # Still update recommendations if requested
                if options['update_recommendations']:
                    self._update_all_recommendations()
            
            # Show statistics
            self._show_statistics()
            
            self.stdout.write(
                self.style.SUCCESS("✅ LightFM real-time update completed")
            )
            
        except Exception as e:
            logger.error(f"Error in real-time update: {str(e)}")
            raise CommandError(f"❌ Error: {str(e)}")

    def _should_retrain(self, options):
        """Determine if we should retrain based on new data"""
        
        # Check if force retrain is requested
        if options['force_retrain']:
            return True
        
        # Check time since last update
        last_update = self._get_last_update_time()
        if last_update:
            hours_since_update = (timezone.now() - last_update).total_seconds() / 3600
            if hours_since_update >= options['check_interval']:
                self.stdout.write(f"⏰ {hours_since_update:.1f} hours since last update")
                return True
        
        # Check for new interactions
        new_interactions = self._count_new_interactions()
        if new_interactions >= options['min_new_interactions']:
            self.stdout.write(f"📊 {new_interactions} new interactions detected")
            return True
        
        # Check for new projects
        new_projects = self._count_new_projects()
        if new_projects > 0:
            self.stdout.write(f"🆕 {new_projects} new projects detected")
            return True
        
        return False

    def _get_last_update_time(self):
        """Get the last time the model was updated"""
        try:
            # Check if model files exist and their modification time
            import os
            model_path = 'lightfm_model.pkl'
            if os.path.exists(model_path):
                return timezone.datetime.fromtimestamp(
                    os.path.getmtime(model_path), 
                    tz=timezone.utc
                )
        except Exception:
            pass
        return None

    def _count_new_interactions(self):
        """Count new interactions since last update"""
        last_update = self._get_last_update_time()
        if not last_update:
            return 0
        
        new_views = ProjectView.objects.filter(created_at__gte=last_update).count()
        new_investments = Investment.objects.filter(created_at__gte=last_update).count()
        
        return new_views + new_investments

    def _count_new_projects(self):
        """Count new projects since last update"""
        last_update = self._get_last_update_time()
        if not last_update:
            return 0
        
        return Project.objects.filter(created_at__gte=last_update).count()

    def _update_all_recommendations(self):
        """Update recommendations for all users"""
        self.stdout.write("🔄 Updating recommendations for all users...")
        
        users = User.objects.all()
        updated_count = 0
        total_users = users.count()
        
        for user in users:
            try:
                if update_lightfm_recommendations_for_user(user):
                    updated_count += 1
                    self.stdout.write(f"   ✅ Updated recommendations for {user.username}")
                else:
                    self.stdout.write(f"   ⚠️ No recommendations for {user.username}")
            except Exception as e:
                self.stdout.write(f"   ❌ Error updating {user.username}: {str(e)}")
        
        self.stdout.write(
            self.style.SUCCESS(f"✅ Updated recommendations for {updated_count}/{total_users} users")
        )

    def _show_statistics(self):
        """Show current statistics"""
        self.stdout.write("\n📊 Current Statistics:")
        
        user_count = User.objects.count()
        project_count = Project.objects.count()
        view_count = ProjectView.objects.count()
        investment_count = Investment.objects.count()
        recommendation_count = Recommendation.objects.count()
        
        self.stdout.write(f"   - Users: {user_count}")
        self.stdout.write(f"   - Projects: {project_count}")
        self.stdout.write(f"   - Views: {view_count}")
        self.stdout.write(f"   - Investments: {investment_count}")
        self.stdout.write(f"   - Stored Recommendations: {recommendation_count}")
        
        # Show recent activity
        recent_views = ProjectView.objects.filter(
            created_at__gte=timezone.now() - timedelta(days=7)
        ).count()
        recent_investments = Investment.objects.filter(
            created_at__gte=timezone.now() - timedelta(days=7)
        ).count()
        
        self.stdout.write(f"   - Recent Views (7 days): {recent_views}")
        self.stdout.write(f"   - Recent Investments (7 days): {recent_investments}") 