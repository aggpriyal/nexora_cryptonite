"""
Django management command to train and manage LightFM recommendation model.
"""

from django.core.management.base import BaseCommand, CommandError
from django.contrib.auth.models import User
from main.ml.lightfm_recommender import (
    initialize_lightfm_recommender,
    retrain_lightfm_model,
    recommender,
    update_lightfm_recommendations_for_user
)
import logging

logger = logging.getLogger(__name__)


class Command(BaseCommand):
    help = 'Train and manage LightFM recommendation model'

    def add_arguments(self, parser):
        parser.add_argument(
            '--retrain',
            action='store_true',
            help='Force retrain the model even if it exists',
        )
        parser.add_argument(
            '--update-recommendations',
            action='store_true',
            help='Update recommendations for all users after training',
        )
        parser.add_argument(
            '--user',
            type=int,
            help='Update recommendations for a specific user only',
        )
        parser.add_argument(
            '--epochs',
            type=int,
            default=30,
            help='Number of training epochs (default: 30)',
        )
        parser.add_argument(
            '--threads',
            type=int,
            default=4,
            help='Number of threads for training (default: 4)',
        )

    def handle(self, *args, **options):
        try:
            self.stdout.write("🚀 Starting LightFM recommendation system...")
            
            # Check if we should retrain
            if options['retrain']:
                self.stdout.write("🔄 Retraining LightFM model...")
                if retrain_lightfm_model():
                    self.stdout.write(
                        self.style.SUCCESS("✅ LightFM model retrained successfully")
                    )
                else:
                    raise CommandError("❌ Failed to retrain LightFM model")
            else:
                # Initialize or load existing model
                self.stdout.write("📚 Initializing LightFM recommender...")
                if initialize_lightfm_recommender():
                    self.stdout.write(
                        self.style.SUCCESS("✅ LightFM recommender initialized successfully")
                    )
                else:
                    raise CommandError("❌ Failed to initialize LightFM recommender")
            
            # Update recommendations if requested
            if options['update_recommendations']:
                self.stdout.write("🔄 Updating recommendations for all users...")
                updated_count = recommender.update_all_recommendations()
                self.stdout.write(
                    self.style.SUCCESS(f"✅ Updated recommendations for {updated_count} users")
                )
            
            # Update recommendations for specific user
            if options['user']:
                try:
                    user = User.objects.get(id=options['user'])
                    self.stdout.write(f"🔄 Updating recommendations for user {user.username}...")
                    if update_lightfm_recommendations_for_user(user):
                        self.stdout.write(
                            self.style.SUCCESS(f"✅ Updated recommendations for {user.username}")
                        )
                    else:
                        self.stdout.write(
                            self.style.WARNING(f"⚠️ No recommendations updated for {user.username}")
                        )
                except User.DoesNotExist:
                    raise CommandError(f"❌ User with ID {options['user']} does not exist")
            
            # Show model statistics
            if recommender.model is not None:
                self.stdout.write("\n📊 Model Statistics:")
                self.stdout.write(f"   - Users in training data: {len(recommender.user_mapping)}")
                self.stdout.write(f"   - Projects in training data: {len(recommender.project_mapping)}")
                
                # Show some sample recommendations
                if User.objects.exists():
                    sample_user = User.objects.first()
                    recommendations = recommender.get_recommendations_for_user(sample_user.id, 5)
                    if recommendations:
                        self.stdout.write(f"   - Sample recommendations for {sample_user.username}:")
                        for project, score in recommendations[:3]:
                            self.stdout.write(f"     • {project.name} (score: {score:.3f})")
            
            self.stdout.write(
                self.style.SUCCESS("\n🎉 LightFM recommendation system is ready!")
            )
            
        except Exception as e:
            logger.error(f"Error in train_lightfm command: {str(e)}")
            raise CommandError(f"❌ Error: {str(e)}") 