from django.core.management.base import BaseCommand
from django.contrib.auth.models import User
from main.ml.lightfm_recommender import update_lightfm_recommendations_for_user
from main.views import update_user_project_analytics
from main.models import Project, ProjectView, Investment
import logging

logger = logging.getLogger(__name__)

class Command(BaseCommand):
    help = 'Update recommendations for all users based on their latest interactions'

    def add_arguments(self, parser):
        parser.add_argument(
            '--force',
            action='store_true',
            help='Force regeneration for all users, even if they have recent recommendations',
        )
        parser.add_argument(
            '--user',
            type=str,
            help='Update recommendations for a specific user only',
        )

    def handle(self, *args, **options):
        self.stdout.write("🔄 Starting recommendation update process...")
        
        if options['user']:
            # Update for specific user
            try:
                user = User.objects.get(username=options['user'])
                self.update_user_recommendations(user, force=options['force'])
            except User.DoesNotExist:
                self.stdout.write(self.style.ERROR(f"User '{options['user']}' not found"))
                return
        else:
            # Update for all users
            users = User.objects.all()
            total_users = users.count()
            updated_count = 0
            
            for i, user in enumerate(users, 1):
                if self.update_user_recommendations(user, force=options['force']):
                    updated_count += 1
                
                # Progress indicator
                if i % 10 == 0:
                    self.stdout.write(f"Progress: {i}/{total_users} users processed")
            
            self.stdout.write(
                self.style.SUCCESS(
                    f"✅ Recommendation update complete! Updated {updated_count}/{total_users} users"
                )
            )

    def update_user_recommendations(self, user, force=False):
        """Update recommendations for a specific user"""
        try:
            # Check if user has any interaction data
            has_investments = Investment.objects.filter(investor=user).exists()
            has_views = ProjectView.objects.filter(user=user).exists()
            
            if not has_investments and not has_views:
                # User has no data, skip
                return False
            
            # Update analytics for all projects the user has interacted with
            if has_investments:
                for investment in Investment.objects.filter(investor=user):
                    update_user_project_analytics(user, investment.project)
            
            if has_views:
                for project_view in ProjectView.objects.filter(user=user):
                    update_user_project_analytics(user, project_view.project)
            
                    # Generate enhanced recommendations using LightFM
        update_lightfm_recommendations_for_user(user)
            
            self.stdout.write(f"  ✅ Updated recommendations for {user.username}")
            return True
            
        except Exception as e:
            self.stdout.write(
                self.style.ERROR(f"  ❌ Error updating recommendations for {user.username}: {str(e)}")
            )
            logger.error(f"Error updating recommendations for user {user.id}: {str(e)}")
            return False 