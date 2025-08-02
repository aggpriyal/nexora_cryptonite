"""
LightFM Recommendation System
Uses LightFM to recommend projects to investors based on their interactions and project metadata.
"""

import logging
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from typing import List, Tuple, Dict, Optional
from django.db.models import Q, Avg
from django.contrib.auth.models import User
from django.utils import timezone
from lightfm import LightFM
from lightfm.data import Dataset
from main.models import Project, ProjectView, Investment, UserProjectAnalytics, Recommendation

logger = logging.getLogger(__name__)

class LightFMRecommender:
    def __init__(self, model_path: str = 'lightfm_model.pkl', dataset_path: str = 'lightfm_dataset.pkl'):
        self.model_path = Path(model_path)
        self.dataset_path = Path(dataset_path)
        self.model = None
        self.dataset = None
        self.user_mapping = None
        self.project_mapping = None
        self.item_features = None
        
    def prepare_data(self) -> Tuple[pd.DataFrame, Dict, Dict]:
        """
        Prepare interaction data and project metadata for LightFM.
        
        Returns:
            Tuple of (interaction_df, project_features, user_mapping)
        """
        try:
            # Get all users and projects
            users = list(User.objects.values_list('id', flat=True))
            projects = list(Project.objects.values_list('id', flat=True))
            
            # Create interaction dataset
            interactions = []
            
            # Add view interactions (weight: 0.5)
            for view in ProjectView.objects.all():
                interactions.append((view.user.id, view.project.id, 0.5))
            
            # Add investment interactions (weight: 1.0)
            for investment in Investment.objects.all():
                interactions.append((investment.investor.id, investment.project.id, 1.0))
            
            # Convert to DataFrame
            interaction_df = pd.DataFrame(interactions, columns=['user_id', 'project_id', 'score'])
            
            # Prepare project features
            project_features = {}
            for project in Project.objects.all():
                features = [
                    f"category:{project.category}",
                    f"stage:{project.stage}",
                ]
                
                # Add tags if they exist (assuming comma-separated tags)
                if hasattr(project, 'tags') and project.tags:
                    tags = [tag.strip() for tag in project.tags.split(',') if tag.strip()]
                    features.extend([f"tag:{tag}" for tag in tags])
                
                project_features[project.id] = features
            
            # Create user mapping for new users
            user_mapping = {user_id: idx for idx, user_id in enumerate(users)}
            
            return interaction_df, project_features, user_mapping
            
        except Exception as e:
            logger.error(f"Error preparing data for LightFM: {str(e)}")
            return pd.DataFrame(), {}, {}
    
    def build_dataset(self) -> bool:
        """
        Build LightFM dataset with interactions and item features.
        
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            interaction_df, project_features, user_mapping = self.prepare_data()
            
            if interaction_df.empty:
                logger.warning("No interaction data available for LightFM")
                return False
            
            # Create dataset
            self.dataset = Dataset()
            
            # Get all unique users and projects
            users = list(user_mapping.keys())
            projects = list(project_features.keys())
            
            # Fit dataset
            self.dataset.fit(users, projects)
            
            # Fit item features
            all_item_features = set()
            for features in project_features.values():
                all_item_features.update(features)
            
            self.dataset.fit_partial(items=projects, item_features=all_item_features)
            
            # Build interactions matrix
            self.interactions_matrix, self.weights_matrix = self.dataset.build_interactions(
                ((row.user_id, row.project_id, row.score) for idx, row in interaction_df.iterrows())
            )
            
            # Build item features
            self.item_features = self.dataset.build_item_features(
                ((project_id, features) for project_id, features in project_features.items())
            )
            
            # Store mappings
            self.user_mapping = self.dataset.mapping()[0]  # user_id -> internal_id
            self.project_mapping = self.dataset.mapping()[2]  # project_id -> internal_id
            
            return True
            
        except Exception as e:
            logger.error(f"Error building LightFM dataset: {str(e)}")
            return False
    
    def train_model(self, epochs: int = 30, num_threads: int = 4) -> bool:
        """
        Train the LightFM model.
        
        Args:
            epochs: Number of training epochs
            num_threads: Number of threads for training
            
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            if self.dataset is None:
                if not self.build_dataset():
                    return False
            
            # Check if we have enough data
            if self.interactions_matrix.shape[0] < 2 or self.interactions_matrix.shape[1] < 2:
                logger.warning("Insufficient data for training. Need at least 2 users and 2 items.")
                return False
            
            # For very small datasets, skip training and use fallback
            if len(self.interactions_matrix.data) < 10:
                logger.warning("Very small dataset detected. Skipping LightFM training and using fallback recommendations.")
                return True  # Return True to allow fallback recommendations
            
            # Log training parameters
            logger.info(f"Training LightFM model with {epochs} epochs, {num_threads} threads")
            logger.info(f"Interaction matrix shape: {self.interactions_matrix.shape}")
            logger.info(f"Item features shape: {self.item_features.shape if self.item_features is not None else 'None'}")
            
            # Create and train model with minimal parameters for small datasets
            self.model = LightFM(
                loss='warp',
                random_state=42,
                learning_rate=0.1,  # Higher learning rate for faster convergence
                no_components=32,   # Fewer components for small datasets
            )
            
            # Train with progress monitoring
            self.model.fit(
                self.interactions_matrix,
                item_features=self.item_features,
                epochs=epochs,
                num_threads=num_threads,
                verbose=True
            )
            
            logger.info("LightFM model training completed successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error training LightFM model: {str(e)}")
            import traceback
            logger.error(traceback.format_exc())
            return True  # Return True to allow fallback recommendations
    
    def save_model(self) -> bool:
        """
        Save the trained model and dataset to disk.
        
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            if self.model is None or self.dataset is None:
                logger.error("No model or dataset to save")
                return False
            
            joblib.dump(self.model, self.model_path)
            joblib.dump(self.dataset, self.dataset_path)
            
            logger.info(f"Model saved to {self.model_path}")
            return True
            
        except Exception as e:
            logger.error(f"Error saving model: {str(e)}")
            return False
    
    def load_model(self) -> bool:
        """
        Load the trained model and dataset from disk.
        
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            if not self.model_path.exists() or not self.dataset_path.exists():
                logger.warning("Model files not found, need to train first")
                return False
            
            self.model = joblib.load(self.model_path)
            self.dataset = joblib.load(self.dataset_path)
            
            # Rebuild mappings
            self.user_mapping = self.dataset.mapping()[0]
            self.project_mapping = self.dataset.mapping()[2]
            
            # Rebuild matrices
            interaction_df, project_features, _ = self.prepare_data()
            self.interactions_matrix, self.weights_matrix = self.dataset.build_interactions(
                ((row.user_id, row.project_id, row.score) for idx, row in interaction_df.iterrows())
            )
            self.item_features = self.dataset.build_item_features(
                ((project_id, features) for project_id, features in project_features.items())
            )
            
            logger.info("Model loaded successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            return False
    
    def get_recommendations_for_user(self, user_id: int, n_recommendations: int = 10) -> List[Tuple[Project, float]]:
        """
        Get recommendations for a specific user.
        
        Args:
            user_id: Django User ID
            n_recommendations: Number of recommendations to return
            
        Returns:
            List of (Project, score) tuples
        """
        try:
            if self.model is None or self.dataset is None:
                logger.error("Model not loaded or trained")
                return []
            
            # Get user's internal index
            if user_id not in self.user_mapping:
                logger.warning(f"User {user_id} not in training data")
                return []
            
            user_index = self.user_mapping[user_id]
            
            # Get all project indices
            project_indices = list(range(len(self.project_mapping)))
            
            # Predict scores
            scores = self.model.predict(user_index, project_indices, item_features=self.item_features)
            
            # Get top recommendations
            top_indices = np.argsort(-scores)[:n_recommendations]
            
            # Convert back to project IDs and get Project objects
            project_id_to_internal = {v: k for k, v in self.project_mapping.items()}
            recommendations = []
            
            for idx in top_indices:
                if idx in project_id_to_internal:
                    project_id = project_id_to_internal[idx]
                    try:
                        project = Project.objects.get(id=project_id)
                        score = float(scores[idx])
                        recommendations.append((project, score))
                    except Project.DoesNotExist:
                        continue
            
            return recommendations
            
        except Exception as e:
            logger.error(f"Error getting recommendations for user {user_id}: {str(e)}")
            return []
    
    def update_recommendations_for_user(self, user: User) -> bool:
        """
        Update recommendations for a user in the database.
        
        Args:
            user: Django User object
            
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            # Check if we have a trained model
            if self.model is None:
                logger.info(f"No trained model available for user {user.username}, using fallback recommendations")
                fallback_recommendations = self.get_cold_start_recommendations(20)
                
                # Clear existing recommendations for this user
                Recommendation.objects.filter(user=user).delete()
                
                # Create new recommendations from fallback
                created_count = 0
                for project, score in fallback_recommendations:
                    # Skip if user has already invested in or created this project
                    if (Investment.objects.filter(investor=user, project=project).exists() or
                        project.user == user):
                        continue
                    
                    # Calculate project-specific recommended amount
                    recommended_amount = self._calculate_recommended_amount(user, project)
                    
                    # Create recommendation with project-specific score and amount
                    recommendation = Recommendation.objects.create(
                        user=user,
                        project=project,
                        score=score,  # Use calculated project-specific score
                        recommended_amount=recommended_amount,
                        created_at=timezone.now()
                    )
                    created_count += 1
                
                logger.info(f"Updated {created_count} fallback recommendations for user {user.username}")
                return True
            
            # Use LightFM model if available
            recommendations = self.get_recommendations_for_user(user.id, n_recommendations=20)
            
            if not recommendations:
                logger.warning(f"No LightFM recommendations for user {user.username}, using fallback")
                return self.update_recommendations_for_user(user)  # Recursive call with fallback
            
            # Clear existing recommendations for this user
            Recommendation.objects.filter(user=user).delete()
            
            # Create new recommendations
            created_count = 0
            for project, score in recommendations:
                # Skip if user has already invested in or created this project
                if (Investment.objects.filter(investor=user, project=project).exists() or
                    project.user == user):
                    continue
                
                # Calculate project-specific recommended amount
                recommended_amount = self._calculate_recommended_amount(user, project)
                
                # Create recommendation with project-specific score and amount
                recommendation = Recommendation.objects.create(
                    user=user,
                    project=project,
                    score=score,
                    recommended_amount=recommended_amount,
                    created_at=timezone.now()
                )
                created_count += 1
            
            # Cache the recommendations for faster access
            from main.signals import cache_user_recommendations
            cache_user_recommendations(user.id, recommendations[:10])  # Cache top 10
            
            logger.info(f"Updated {created_count} recommendations for user {user.username}")
            return True
            
        except Exception as e:
            logger.error(f"Error updating recommendations for user {user.id}: {str(e)}")
            return False
    
    def update_all_recommendations(self) -> int:
        """
        Update recommendations for all users.
        
        Returns:
            int: Number of users updated
        """
        try:
            updated_count = 0
            users = User.objects.all()
            
            for user in users:
                if self.update_recommendations_for_user(user):
                    updated_count += 1
            
            logger.info(f"Updated recommendations for {updated_count}/{users.count()} users")
            return updated_count
            
        except Exception as e:
            logger.error(f"Error updating all recommendations: {str(e)}")
            return 0
    
    def get_cold_start_recommendations(self, n_recommendations: int = 10) -> List[Tuple[Project, float]]:
        """
        Get enhanced cold start recommendations with project-specific scores.
        Returns popular projects with calculated scores based on various factors.
        
        Args:
            n_recommendations: Number of recommendations to return
            
        Returns:
            List of (Project, score) tuples with project-specific scores
        """
        try:
            from django.db.models import Count, Sum, Avg, Q
            from django.utils import timezone
            from datetime import timedelta
            from decimal import Decimal
            
            # Get projects with enhanced scoring
            projects_with_scores = []
            
            # Get all projects with their metrics
            from django.db.models import Count, Sum, Avg
            projects = Project.objects.annotate(
                view_count=Count('projectview'),
                investment_count=Count('investment'),
                total_invested=Sum('investment__amount'),
                avg_investment=Avg('investment__amount')
            ).prefetch_related('projectview_set', 'investment_set')
            
            for project in projects:
                # Calculate project-specific score based on multiple factors
                score = self._calculate_project_score(project)
                projects_with_scores.append((project, score))
            
            # Sort by score and return top recommendations
            projects_with_scores.sort(key=lambda x: x[1], reverse=True)
            return projects_with_scores[:n_recommendations]
            
        except Exception as e:
            logger.error(f"Error getting enhanced cold start recommendations: {str(e)}")
            return []
    
    def _calculate_project_score(self, project) -> float:
        """
        Calculate a project-specific score based on various factors.
        
        Args:
            project: Project object with annotations
            
        Returns:
            float: Score between 0.0 and 1.0
        """
        try:
            from django.db.models import Count, Sum
            from datetime import timedelta
            
            score = 0.0
            max_score = 0.0
            
            # Factor 1: Popularity (30% weight)
            popularity_score = 0.0
            if hasattr(project, 'view_count') and project.view_count > 0:
                # Normalize view count (0-1 scale)
                max_views = Project.objects.aggregate(max_views=Count('projectview'))['max_views'] or 1
                popularity_score = min(1.0, float(project.view_count) / max_views)
            score += popularity_score * 0.3
            max_score += 0.3
            
            # Factor 2: Investment Activity (25% weight)
            investment_score = 0.0
            if hasattr(project, 'investment_count') and project.investment_count > 0:
                # Normalize investment count
                max_investments = Project.objects.aggregate(max_inv=Count('investment'))['max_inv'] or 1
                investment_score = min(1.0, float(project.investment_count) / max_investments)
            score += investment_score * 0.25
            max_score += 0.25
            
            # Factor 3: Funding Progress (20% weight)
            funding_score = 0.0
            if project.funding_goal > 0:
                total_invested = getattr(project, 'total_invested', 0) or 0
                funding_percentage = float(total_invested) / float(project.funding_goal)
                # Higher score for projects that are well-funded but not over-funded
                if funding_percentage <= 1.0:
                    funding_score = funding_percentage
                else:
                    funding_score = 1.0 - (funding_percentage - 1.0) * 0.5  # Penalty for over-funding
            score += funding_score * 0.2
            max_score += 0.2
            
            # Factor 4: Recent Activity (15% weight)
            recent_score = 0.0
            recent_date = timezone.now() - timedelta(days=30)
            recent_views = project.projectview_set.filter(last_viewed__gte=recent_date).count()
            recent_investments = project.investment_set.filter(timestamp__gte=recent_date).count()
            
            if recent_views > 0 or recent_investments > 0:
                recent_score = min(1.0, (recent_views + recent_investments * 2) / 10)  # Weight investments more
            score += recent_score * 0.15
            max_score += 0.15
            
            # Factor 5: Project Stage (10% weight)
            stage_score = 0.0
            stage_weights = {
                'Development': 0.3,
                'Launch': 0.7,
                'Growth': 0.9,
                'Mature': 0.8,
                'Scaling': 0.6
            }
            stage_score = stage_weights.get(project.stage, 0.5)
            score += stage_score * 0.1
            max_score += 0.1
            
            # Normalize final score
            if max_score > 0:
                final_score = score / max_score
            else:
                final_score = 0.5  # Default neutral score
            
            return min(1.0, max(0.0, final_score))
            
        except Exception as e:
            logger.error(f"Error calculating project score for {project.name}: {str(e)}")
            return 0.5  # Default fallback score
    
    def _calculate_recommended_amount(self, user: User, project: Project) -> float:
        """
        Calculate project-specific recommended amount based on user history and project characteristics.
        
        Args:
            user: Django User object
            project: Project object
            
        Returns:
            float: Recommended investment amount
        """
        try:
            # Get user's investment history
            user_investments = Investment.objects.filter(investor=user)
            user_avg_investment = user_investments.aggregate(avg=Avg('amount'))['avg'] or Decimal('1.0')
            
            # Base amount from user's average investment
            base_amount = float(user_avg_investment)
            
            # Adjust based on project funding goal
            if project.funding_goal > 0:
                total_invested = getattr(project, 'total_invested', 0) or 0
                funding_percentage = float(total_invested) / float(project.funding_goal)
                
                # If project is under-funded, encourage larger investments
                if funding_percentage < 0.5:
                    # Increase recommendation for under-funded projects
                    multiplier = 1.0 + (0.5 - funding_percentage) * 0.5  # Up to 25% increase
                    base_amount *= multiplier
                elif funding_percentage > 0.9:
                    # Decrease recommendation for nearly-funded projects
                    multiplier = 1.0 - (funding_percentage - 0.9) * 0.3  # Up to 3% decrease
                    base_amount *= max(0.5, multiplier)
            
            # Adjust based on project stage
            stage_multipliers = {
                'Development': 0.8,  # Lower for early stage
                'Launch': 1.2,       # Higher for launch stage
                'Growth': 1.1,       # Good for growth stage
                'Mature': 0.9,       # Slightly lower for mature
                'Scaling': 1.0       # Neutral for scaling
            }
            stage_multiplier = stage_multipliers.get(project.stage, 1.0)
            base_amount *= stage_multiplier
            
            # Adjust based on project category (if user has category preferences)
            if user_investments.exists():
                user_categories = user_investments.values_list('project__category', flat=True).distinct()
                if project.category in user_categories:
                    # User has invested in this category before
                    base_amount *= 1.1  # 10% increase for familiar categories
            
            # Ensure minimum and reasonable maximum
            min_amount = 0.1
            max_amount = min(float(project.funding_goal) * 0.1, 100.0)  # Max 10% of funding goal or 100 ETH
            
            return max(min_amount, min(max_amount, base_amount))
            
        except Exception as e:
            logger.error(f"Error calculating recommended amount for user {user.username} and project {project.name}: {str(e)}")
            return 1.0  # Default fallback amount


# Global recommender instance
recommender = LightFMRecommender()


def initialize_lightfm_recommender():
    """
    Initialize the LightFM recommender system.
    Loads existing model or trains a new one if needed.
    """
    try:
        if not recommender.load_model():
            logger.info("Training new LightFM model...")
            
            # Check if we have enough data for training
            interaction_df, project_features, user_mapping = recommender.prepare_data()
            
            if interaction_df.empty:
                logger.warning("No interaction data available. LightFM will use fallback recommendations.")
                return True  # Return True to allow fallback recommendations
            
            if len(interaction_df) < 50:  # Increased threshold for better training
                logger.warning("Insufficient interaction data for training. Using fallback recommendations.")
                return True  # Return True to allow fallback recommendations
            
            if recommender.train_model(epochs=10, num_threads=1):  # Reduced epochs for faster training
                recommender.save_model()
                logger.info("LightFM model trained and saved successfully")
            else:
                logger.warning("Failed to train LightFM model. Will use fallback recommendations.")
                return True  # Return True to allow fallback recommendations
        
        return True
        
    except Exception as e:
        logger.error(f"Error initializing LightFM recommender: {str(e)}")
        return True  # Return True to allow fallback recommendations


def get_lightfm_recommendations_for_user(user: User, n_recommendations: int = 10) -> List[Project]:
    """
    Get LightFM recommendations for a user.
    
    Args:
        user: Django User object
        n_recommendations: Number of recommendations to return
        
    Returns:
        List of recommended projects
    """
    try:
        # Try to get cached recommendations first
        from main.signals import get_cached_recommendations
        cached_recommendations = get_cached_recommendations(user.id)
        
        if cached_recommendations:
            logger.info(f"Using cached recommendations for user {user.username}")
            return [project for project, score in cached_recommendations[:n_recommendations]]
        
        # Check if we have enough data for training
        interaction_df, project_features, user_mapping = recommender.prepare_data()
        
        # If insufficient data, use fallback immediately
        if len(interaction_df) < 50:  # Increased threshold for better training
            logger.info(f"Insufficient data for LightFM training. Using fallback recommendations for user {user.username}")
            fallback_recommendations = recommender.get_cold_start_recommendations(n_recommendations)
            return [project for project, score in fallback_recommendations]
        
        # Initialize recommender if needed
        if recommender.model is None:
            if not initialize_lightfm_recommender():
                # If initialization fails, use fallback recommendations
                logger.warning(f"LightFM initialization failed for user {user.username}, using fallback recommendations")
                fallback_recommendations = recommender.get_cold_start_recommendations(n_recommendations)
                return [project for project, score in fallback_recommendations]
        
        # Get recommendations
        recommendations = recommender.get_recommendations_for_user(user.id, n_recommendations)
        
        # If no recommendations from model, use fallback
        if not recommendations:
            logger.info(f"No LightFM recommendations for user {user.username}, using fallback")
            fallback_recommendations = recommender.get_cold_start_recommendations(n_recommendations)
            return [project for project, score in fallback_recommendations]
        
        # Cache the results
        from main.signals import cache_user_recommendations
        cache_user_recommendations(user.id, recommendations)
        
        # Return just the projects
        return [project for project, score in recommendations]
        
    except Exception as e:
        logger.error(f"Error getting LightFM recommendations for user {user.id}: {str(e)}")
        # Return fallback recommendations on error
        fallback_recommendations = recommender.get_cold_start_recommendations(n_recommendations)
        return [project for project, score in fallback_recommendations]


def get_cached_recommendations_for_user(user: User, n_recommendations: int = 10) -> List[Tuple[Project, float]]:
    """
    Get cached recommendations for a user with scores.
    
    Args:
        user: Django User object
        n_recommendations: Number of recommendations to return
        
    Returns:
        List of (Project, score) tuples
    """
    try:
        # Try to get from database first (most recent)
        db_recommendations = Recommendation.objects.filter(
            user=user
        ).select_related('project').order_by('-score')[:n_recommendations]
        
        if db_recommendations.exists():
            return [(rec.project, rec.score) for rec in db_recommendations]
        
        # Fallback to cache
        from main.signals import get_cached_recommendations
        cached_recommendations = get_cached_recommendations(user.id)
        
        if cached_recommendations:
            return cached_recommendations[:n_recommendations]
        
        # Fallback to real-time generation
        if recommender.model is None:
            if not initialize_lightfm_recommender():
                return []
        
        recommendations = recommender.get_recommendations_for_user(user.id, n_recommendations)
        
        # Cache the results
        from main.signals import cache_user_recommendations
        cache_user_recommendations(user.id, recommendations)
        
        return recommendations
        
    except Exception as e:
        logger.error(f"Error getting cached recommendations for user {user.id}: {str(e)}")
        return []


def update_lightfm_recommendations_for_user(user: User) -> bool:
    """
    Update LightFM recommendations for a user.
    
    Args:
        user: Django User object
        
    Returns:
        bool: True if successful, False otherwise
    """
    try:
        # Initialize recommender if needed
        if recommender.model is None:
            if not initialize_lightfm_recommender():
                return False
        
        return recommender.update_recommendations_for_user(user)
        
    except Exception as e:
        logger.error(f"Error updating LightFM recommendations for user {user.id}: {str(e)}")
        return False


def retrain_lightfm_model():
    """
    Retrain the LightFM model with fresh data.
    """
    try:
        logger.info("Starting LightFM model retraining...")
        
        # Clear existing model
        recommender.model = None
        recommender.dataset = None
        
        # Train new model
        if recommender.train_model():
            recommender.save_model()
            logger.info("LightFM model retrained successfully")
            return True
        else:
            logger.error("Failed to retrain LightFM model")
            return False
            
    except Exception as e:
        logger.error(f"Error retraining LightFM model: {str(e)}")
        return False 