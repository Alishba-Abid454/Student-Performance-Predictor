"""
Prediction module for user input
"""

import numpy as np
import pandas as pd
import joblib
import config
from datetime import datetime
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class StudentPredictor:
    def __init__(self, model_path=None):
        """
        Initialize the predictor
        
        Args:
            model_path: Path to saved model
        """
        self.model = None
        self.model_path = model_path or config.MODELS_DIR / 'best_model.pkl'
        self.load_model()
        
        # Store prediction history
        self.prediction_history = []
        
    def load_model(self):
        """
        Load the trained model
        """
        try:
            self.model = joblib.load(self.model_path)
            logger.info(f"✅ Model loaded from {self.model_path}")
            return True
        except FileNotFoundError:
            logger.error(f"❌ Model not found at {self.model_path}")
            logger.info("Please train a model first using model_trainer.py")
            return False
        except Exception as e:
            logger.error(f"❌ Error loading model: {e}")
            return False

        # Makes a prediction for a single student
    def predict(self, studytime, absences, G1, G2, failures=None, age=None):
        """
        Make a prediction for a single student using your dataset features
        
        Args:
            studytime: Weekly study time (1-4)
            absences: Number of absences
            G1: First period grade (0-20)
            G2: Second period grade (0-20)
            failures: Past failures (optional)
            age: Student age (optional)
            
        Returns:
            Dictionary with prediction results
        """
        if self.model is None:
            logger.error("❌ Model not loaded!")
            return None
        
        # Validate inputs
        feature_names = ['studytime', 'absences', 'G1', 'G2', 'failures', 'age']
        input_data = pd.DataFrame([[
        studytime, 
        absences, 
        G1, 
        G2, 
        failures, 
        age
        ]], columns=feature_names)        
        # Make prediction
        predicted_marks = self.model.predict(input_data)[0]
        predicted_marks = np.clip(predicted_marks, 0, 20)  # G3 is out of 20
        
        # Convert to percentage for display
        predicted_percentage = (predicted_marks / 20) * 100
        
        # Get grade and interpretation
        grade_info = self.get_grade_info(predicted_percentage)
        
        # Create result dictionary
        result = {
            'prediction': round(predicted_marks, 2),
            'prediction_percentage': round(predicted_percentage, 2),
            'input_data': {
                'studytime': studytime,
                'absences': absences,
                'G1': G1,
                'G2': G2,
                'failures': failures,
                'age': age
            },
            'grade': grade_info['grade'],
            'interpretation': grade_info['interpretation'],
            'emoji': grade_info['emoji'],
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        # Store in history
        self.prediction_history.append(result)
        
        logger.info(f"🎯 Prediction: {predicted_marks:.2f}/20 ({predicted_percentage:.1f}%)")
        
        return result
    
    def get_grade_info(self, marks):
        """
        Get grade and interpretation based on marks
        """
        if marks >= 85:
            grade = 'A+'
            interpretation = 'Outstanding! You are among the top performers!'
            emoji = '🏆'
        elif marks >= 80:
            grade = 'A'
            interpretation = 'Excellent! Keep up the great work!'
            emoji = '🌟'
        elif marks >= 70:
            grade = 'B'
            interpretation = 'Good performance! Room for improvement!'
            emoji = '👍'
        elif marks >= 60:
            grade = 'C'
            interpretation = 'Average. Consider improving study habits!'
            emoji = '📖'
        elif marks >= 50:
            grade = 'D'
            interpretation = 'Needs improvement. Focus on weak areas!'
            emoji = '📚'
        else:
            grade = 'F'
            interpretation = 'Needs significant improvement. Seek help!'
            emoji = '⚠️'
        
        return {
            'grade': grade,
            'interpretation': interpretation,
            'emoji': emoji
        }
    
    def predict_batch(self, data_df):
        """
        Make predictions for multiple students
        
        Args:
            data_df: DataFrame with features
            
        Returns:
            DataFrame with predictions
        """
        if self.model is None:
            logger.error("❌ Model not loaded!")
            return None
        
        features = ['studytime', 'absences', 'G1', 'G2', 'failures', 'age']
        
        # Check if all required columns exist
        missing_cols = [col for col in features if col not in data_df.columns]
        if missing_cols:
            raise ValueError(f"Missing columns: {missing_cols}")
        
        # Make predictions
        predictions = self.model.predict(data_df[features])
        predictions = np.clip(predictions, 0, 100)
        
        # Add predictions to dataframe
        result_df = data_df.copy()
        result_df['predicted_marks'] = predictions.round(2)
        
        # Add grades
        result_df['grade'] = result_df['predicted_marks'].apply(
            lambda x: self.get_grade_info(x)['grade']
        )
        
        # Save to file
        output_path = config.OUTPUTS_DIR / 'predictions.csv'
        result_df.to_csv(output_path, index=False)
        logger.info(f"✅ Batch predictions saved to {output_path}")
        
        return result_df
    
    def get_prediction_history(self, n=None):
        """
        Get prediction history
        
        Args:
            n: Number of recent predictions to return
        """
        
        #If n is provided → Returns last n predictions
        #If n is None → Returns all predictions
        if n is not None:
            return self.prediction_history[-n:]
        return self.prediction_history
    
    def clear_history(self):
        """Clear prediction history"""
        self.prediction_history = []
        logger.info("✅ Prediction history cleared")

# Standalone test
if __name__ == "__main__":
    predictor = StudentPredictor()
    
    # Test prediction
    result = predictor.predict(
        studytime=2,
        absences=10,
        G1=10,
        G2=18,
        failures=2,
        age=21
    )
    
    if result:
        print("\n" + "="*50)
        print("🎯 PREDICTION RESULT")
        print("="*50)
        print(f"📊 Predicted Grade (G3): {result['prediction']}/20")
        print(f"📊 Percentage: {result['prediction_percentage']}%")
        print(f"🏆 Grade: {result['grade']}")
        print(f"📝 {result['emoji']} {result['interpretation']}")