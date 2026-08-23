"""
Model training and evaluation module
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
#Split data into testing and training sets and Performs cross-validation
from sklearn.linear_model import LinearRegression, Ridge, Lasso
#Linear Regression: Simple straight-line model
#Ridge Regression: Linear with L2 regularization (prevents overfitting)
#Lasso Regression: Linear with L1 regularization (can shrink features to zero)
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
#Random Forest: Many decision trees combined , Gradient Boosting: Builds trees sequentially, each fixing previous errors
from sklearn.svm import SVR #Support Vector Regression - finds the best line that fits within a margin
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import logging
import json
from datetime import datetime
import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelTrainer:
    def __init__(self, X, y, test_size=None):
        """
        Initialize ModelTrainer
        
        Args:
            X: Feature matrix
            y: Target vector
            test_size: Test set size (default from config)
        """
        self.X = X
        self.y = y
        self.test_size = test_size or config.TEST_SIZE
        #Initializes empty dictionaries/variables
        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_model_name = None
        
        # Split data
        self.split_data()
        
    def split_data(self):
        """
        Split data into train and test sets
        """
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, 
            test_size=self.test_size, 
            random_state=config.RANDOM_STATE
        )
        
        logger.info(f"✅ Training set: {len(self.X_train)} samples")
        logger.info(f"✅ Testing set: {len(self.X_test)} samples")
        
    def create_models(self):
        """
        Create dictionary of models to train
        """
        self.models = {
            'Linear Regression': LinearRegression(**config.MODEL_PARAMS['linear_regression']),
            'Random Forest': RandomForestRegressor(**config.MODEL_PARAMS['random_forest']),
            'Ridge Regression': Ridge(alpha=1.0),
            'Lasso Regression': Lasso(alpha=0.1),
            'Gradient Boosting': GradientBoostingRegressor(
                n_estimators=100, 
                learning_rate=0.1,
                random_state=config.RANDOM_STATE
            ),
            'SVR': SVR(kernel='rbf', C=1.0, epsilon=0.1)
            # kernel='rbf' → Radial Basis Function kernel (non-linear)
            # C=1.0 → Penalty for errors
            # epsilon=0.1 → Margin of tolerance
        }
        
        logger.info(f"✅ Created {len(self.models)} models")
        return self.models
    
    def train_all_models(self):
        """
        Train all models and evaluate them
        """
        if not self.models:
            self.create_models()
        
        logger.info("\n" + "="*50)
        logger.info("🤖 TRAINING MODELS")
        logger.info("="*50)
        
        for name, model in self.models.items():
            try:
                logger.info(f"\n📚 Training {name}...")
                model.fit(self.X_train, self.y_train)
                
                # Make predictions
                y_pred_train = model.predict(self.X_train)
                y_pred_test = model.predict(self.X_test)
                
                # Calculate metrics
                results = {
                    'train_r2': r2_score(self.y_train, y_pred_train),
                    'test_r2': r2_score(self.y_test, y_pred_test),
                    'train_mse': mean_squared_error(self.y_train, y_pred_train),
                    'test_mse': mean_squared_error(self.y_test, y_pred_test),
                    'train_mae': mean_absolute_error(self.y_train, y_pred_train),
                    'test_mae': mean_absolute_error(self.y_test, y_pred_test),
                    'test_rmse': np.sqrt(mean_squared_error(self.y_test, y_pred_test))
                }
                
                # Cross-validation score
                cv_scores = cross_val_score(model, self.X, self.y, cv=5)
                #5-fold cross-validation ,Splits data into 5 parts
 #Fold 1: [Train][Train][Train][Train][Test] ,    Fold 2: [Test][Train][Train][Train][Train] etc 
               
                results['cv_mean'] = cv_scores.mean()
                results['cv_std'] = cv_scores.std()
                
                self.results[name] = results
                
                logger.info(f"   ✅ Test R²: {results['test_r2']:.4f}")
                logger.info(f"   ✅ CV Mean: {results['cv_mean']:.4f}")
                
            except Exception as e:
                logger.error(f"❌ Error training {name}: {e}")
                continue
        
        self.select_best_model()
        return self.results
    
    def select_best_model(self):
        """
        Select the best model based on test R² score
        """
        if not self.results:
            self.train_all_models()
        
        best_score = -float('inf') #initialize with worst possible score (-ve infinity)
        best_name = None
        
        for name, results in self.results.items():
            if results['test_r2'] > best_score:
                best_score = results['test_r2']
                best_name = name
        
        self.best_model_name = best_name
        self.best_model = self.models[best_name]
        
        logger.info("\n" + "="*50)
        logger.info(f"🏆 BEST MODEL: {best_name}")
        logger.info(f"📊 R² Score: {best_score:.4f}")
        logger.info("="*50)
        
        # Save the best model
        self.save_model()
        
        return best_name, best_score
    
    def save_model(self):
        """
        Save the best model to disk
        """
        if self.best_model is not None:
            #aves the model as best_model.pkl in the models/ folder
            model_path = config.MODELS_DIR / 'best_model.pkl'
            joblib.dump(self.best_model, model_path)
            logger.info(f"✅ Model saved to {model_path}")
            
            # Save results
            results_path = config.OUTPUTS_DIR / 'model_metrics.json'
            with open(results_path, 'w') as f: #open file in a write mode 
                json.dump({
                    'best_model': self.best_model_name,
                    'results': self.results,
                    'timestamp': str(datetime.now())
                }, f, indent=4)
                #Writes JSON data to the file with 4-space indentation
            
            logger.info(f"✅ Results saved to {results_path}")
    
    def load_model(self, model_path=None):
        """
        Load a saved model
        """
        if model_path is None:
            model_path = config.MODELS_DIR / 'best_model.pkl'
        
        try:
            self.best_model = joblib.load(model_path)
            logger.info(f"✅ Model loaded from {model_path}")
            return self.best_model
        except FileNotFoundError:
            logger.error(f"❌ Model file not found at {model_path}")
            return None
    
    def evaluate_features_importance(self):
        """
        Analyze feature importance
        """
        if self.best_model is None:
            logger.error("❌ No model trained yet!")
            return None
        
        if hasattr(self.best_model, 'feature_importances_'):
            importance = self.best_model.feature_importances_
            features = self.X.columns
            
            feature_importance_df = pd.DataFrame({
                'Feature': features,
                'Importance': importance
            }).sort_values('Importance', ascending=False)
            
            print("\n📊 Feature Importance:")
            print(feature_importance_df)
            
            # Save to file
            imp_path = config.OUTPUTS_DIR / 'feature_importance.csv'
            feature_importance_df.to_csv(imp_path, index=False)
            logger.info(f"✅ Feature importance saved to {imp_path}")
            
            return feature_importance_df
        
        logger.info("ℹ️ This model doesn't provide feature importance")
        return None

# Standalone test
if __name__ == "__main__":
    # Test the ModelTrainer
    from data_loader import DataLoader
    
    loader = DataLoader()
    loader.load_data()
    X, y = loader.preprocess_data()
    
    trainer = ModelTrainer(X, y)
    trainer.create_models()
    trainer.train_all_models()
    trainer.evaluate_features_importance()