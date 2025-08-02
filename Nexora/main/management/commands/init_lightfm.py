"""
Django management command to initialize LightFM recommendation system.
This command should be run once to set up the LightFM system.
"""

from django.core.management.base import BaseCommand, CommandError
from django.contrib.auth.models import User
from main.ml.lightfm_recommender import (
    initialize_lightfm_recommender,
    recommender,
    update_lightfm_recommendations_for_user
)
from main.models import Project, ProjectView, Investment
import logging

logger = logging.getLogger(__name__)


class Command(BaseCommand):
    help = 'Initialize LightFM recommendation system'

    def add_arguments(self, parser):
        parser.add_argument(
            '--force',
            action='store_true',
            help='Force retrain even if model exists',
        )
        parser.add_argument(
            '--generate-recommendations',
            action='store_true',
            help='Generate recommendations for all users after training',
        )

    def handle(self, *args, **options):
        try:
            self.stdout.write("🚀 Initializing LightFM Recommendation System...")
            
            # Check if we have enough data
            user_count = User.objects.count()
            project_count = Project.objects.count()
            view_count = ProjectView.objects.count()
            investment_count = Investment.objects.count()
            
            self.stdout.write(f"📊 Data Statistics:")
            self.stdout.write(f"   - Users: {user_count}")
            self.stdout.write(f"   - Projects: {project_count}")
            self.stdout.write(f"   - Project Views: {view_count}")
            self.stdout.write(f"   - Investments: {investment_count}")
            
            if user_count == 0 or project_count == 0:
                raise CommandError("❌ Need at least one user and one project to train the model")
            
            if view_count == 0 and investment_count == 0:
                self.stdout.write(
                    self.style.WARNING("⚠️ No interaction data found. Model will be trained with minimal data.")
                )
            
            # Initialize LightFM system
            if options['force']:
                self.stdout.write("🔄 Force training new LightFM model...")
                # Clear existing model
                recommender.model = None
                recommender.dataset = None
            
            success = initialize_lightfm_recommender()
            
            if not success:
                raise CommandError("❌ Failed to initialize LightFM recommender")
            
            self.stdout.write(
                self.style.SUCCESS("✅ LightFM system initialized successfully")
            )
            
            # Show model statistics
            if recommender.model is not None:
                self.stdout.write("\n📊 Model Statistics:")
                self.stdout.write(f"   - Users in training data: {len(recommender.user_mapping)}")
                self.stdout.write(f"   - Projects in training data: {len(recommender.project_mapping)}")
                
                # Test recommendations for first user
                if User.objects.exists():
                    test_user = User.objects.first()
                    recommendations = recommender.get_recommendations_for_user(test_user.id, 5)
                    if recommendations:
                        self.stdout.write(f"   - Sample recommendations for {test_user.username}:")
                        for project, score in recommendations[:3]:
                            self.stdout.write(f"     • {project.name} (score: {score:.3f})")
                    else:
                        self.stdout.write(f"   - No recommendations available for {test_user.username}")
            
            # Generate recommendations for all users if requested
            if options['generate_recommendations']:
                self.stdout.write("\n🔄 Generating recommendations for all users...")
                updated_count = 0
                total_users = User.objects.count()
                
                for user in User.objects.all():
                    if update_lightfm_recommendations_for_user(user):
                        updated_count += 1
                        self.stdout.write(f"   ✅ Updated recommendations for {user.username}")
                    else:
                        self.stdout.write(f"   ⚠️ No recommendations for {user.username}")
                
                self.stdout.write(
                    self.style.SUCCESS(f"\n✅ Generated recommendations for {updated_count}/{total_users} users")
                )
            
            self.stdout.write(
                self.style.SUCCESS("\n🎉 LightFM Recommendation System is ready!")
            )
            self.stdout.write("\n📝 Next steps:")
            self.stdout.write("   1. Run 'python manage.py train_lightfm --update-recommendations' to update all recommendations")
            self.stdout.write("   2. Run 'python manage.py train_lightfm --retrain' to retrain the model")
            self.stdout.write("   3. Use the API endpoints to get recommendations")
            
        except Exception as e:
            logger.error(f"Error in init_lightfm command: {str(e)}")
            raise CommandError(f"❌ Error: {str(e)}") 