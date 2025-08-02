#!/usr/bin/env python
"""
LightFM Initialization Script
This script initializes the LightFM recommendation system for the Nexora project.
"""

import os
import sys
import django

# Add the project directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Setup Django
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'app.settings')
django.setup()

from django.contrib.auth.models import User
from main.models import Project, ProjectView, Investment
from main.ml.lightfm_recommender import LightFMRecommender, initialize_lightfm_recommender

def main():
    """Initialize LightFM recommendation system"""
    print("🚀 Initializing LightFM Recommendation System...")
    print("=" * 60)
    
    # Check data availability
    user_count = User.objects.count()
    project_count = Project.objects.count()
    view_count = ProjectView.objects.count()
    investment_count = Investment.objects.count()
    
    print(f"📊 Current Data Statistics:")
    print(f"   - Users: {user_count}")
    print(f"   - Projects: {project_count}")
    print(f"   - Project Views: {view_count}")
    print(f"   - Investments: {investment_count}")
    
    if user_count == 0 or project_count == 0:
        print("❌ Need at least one user and one project to initialize LightFM")
        return False
    
    # Initialize LightFM system
    print("\n🔧 Initializing LightFM Recommender...")
    try:
        success = initialize_lightfm_recommender()
        
        if success:
            print("✅ LightFM system initialized successfully!")
            
            # Test basic functionality
            print("\n🧪 Testing basic functionality...")
            recommender = LightFMRecommender()
            
            if recommender.model is not None:
                print("✅ Model loaded successfully")
                
                # Test recommendations for first user
                if User.objects.exists():
                    test_user = User.objects.first()
                    print(f"\n🎯 Testing recommendations for user: {test_user.username}")
                    
                    recommendations = recommender.get_recommendations_for_user(test_user.id, 5)
                    if recommendations:
                        print(f"✅ Generated {len(recommendations)} recommendations:")
                        for i, (project, score) in enumerate(recommendations[:3], 1):
                            print(f"   {i}. {project.name} (score: {score:.3f})")
                    else:
                        print("⚠️ No recommendations generated (expected with minimal data)")
                
                print("\n🎉 LightFM is ready to use!")
                print("\n📝 Next steps:")
                print("   1. Run 'python manage.py init_lightfm --generate-recommendations' to generate recommendations for all users")
                print("   2. Run 'python manage.py train_lightfm --retrain' to retrain the model")
                print("   3. Use the API endpoints to get recommendations")
                
                return True
            else:
                print("❌ Model not loaded properly")
                return False
        else:
            print("❌ Failed to initialize LightFM system")
            return False
            
    except Exception as e:
        print(f"❌ Error initializing LightFM: {str(e)}")
        return False

if __name__ == "__main__":
    success = main()
    if success:
        print("\n✅ LightFM initialization completed successfully!")
    else:
        print("\n❌ LightFM initialization failed!")
        sys.exit(1) 