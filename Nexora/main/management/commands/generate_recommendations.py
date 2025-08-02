from django.core.management.base import BaseCommand
from django.contrib.auth.models import User
from main.views import (
    generate_recommendations_for_user, 
    generate_enhanced_recommendations_for_user,
    update_user_project_analytics
)
from main.models import Project, UserProjectAnalytics


class Command(BaseCommand):
    help = 'Generate recommendations for all users'

    def add_arguments(self, parser):
        parser.add_argument(
            '--user',
            type=str,
            help='Generate recommendations for a specific user only'
        )
        parser.add_argument(
            '--update-analytics',
            action='store_true',
            help='Update user project analytics before generating recommendations'
        )
        parser.add_argument(
            '--enhanced',
            action='store_true',
            help='Use enhanced TF-IDF recommendation algorithm'
        )

    def handle(self, *args, **options):
        if options['user']:
            try:
                user = User.objects.get(username=options['user'])
                self.stdout.write(f'Generating recommendations for user: {user.username}')
                
                if options['enhanced']:
                    generate_enhanced_recommendations_for_user(user)
                    self.stdout.write(
                        self.style.SUCCESS(f'Successfully generated enhanced recommendations for {user.username}')
                    )
                else:
                    generate_recommendations_for_user(user)
                    self.stdout.write(
                        self.style.SUCCESS(f'Successfully generated recommendations for {user.username}')
                    )
            except User.DoesNotExist:
                self.stdout.write(
                    self.style.ERROR(f'User {options["user"]} does not exist')
                )
        else:
            # Update analytics for all users if requested
            if options['update_analytics']:
                self.stdout.write('Updating user project analytics...')
                users = User.objects.all()
                projects = Project.objects.all()
                
                for user in users:
                    for project in projects:
                        update_user_project_analytics(user, project)
                
                self.stdout.write(
                    self.style.SUCCESS('Successfully updated all user project analytics')
                )
            
            # Generate recommendations for all users
            self.stdout.write('Generating recommendations for all users...')
            users = User.objects.all()
            
            for user in users:
                if options['enhanced']:
                    generate_enhanced_recommendations_for_user(user)
                else:
                    generate_recommendations_for_user(user)
            
            self.stdout.write(
                self.style.SUCCESS(f'Successfully generated recommendations for {users.count()} users')
            ) 