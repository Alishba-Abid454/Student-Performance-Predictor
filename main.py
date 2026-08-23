"""
Main entry point for the Student Performance Predictor
"""

import sys     # System operations (exiting the program)
import os
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from data_loader import DataLoader
from model_trainer import ModelTrainer
from predictor import StudentPredictor
from utils import create_all_visualizations
import config
import logging

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

def print_header():
    """Print application header"""
    print("\n" + "="*60)
    print("🎓 STUDENT PERFORMANCE PREDICTOR")
    print("="*60)
    print("Predict student final marks based on study habits")
    print("="*60 + "\n")

def run_training_pipeline():
    """
    Run the complete training pipeline
    """
    print_header()
    
    # Step 1: Load Data
    logger.info("📊 STEP 1: Loading Data")
    logger.info("-" * 40)
    loader = DataLoader()
    data = loader.load_data()
    loader.explore_data()
    X, y = loader.preprocess_data()
    
    # Step 2: Train Models
    logger.info("\n🤖 STEP 2: Training Models")
    logger.info("-" * 40)
    trainer = ModelTrainer(X, y)
    trainer.create_models()
    results = trainer.train_all_models()
    trainer.evaluate_features_importance()
    
    # Step 3: Create Visualizations
    logger.info("\n📊 STEP 3: Creating Visualizations")
    logger.info("-" * 40)
    create_all_visualizations(
        data, 
        results, 
        trainer.y_test, 
        trainer.best_model.predict(trainer.X_test),
        trainer.best_model_name
    )
    
    logger.info("\n✅ Training pipeline completed successfully!")
    logger.info(f"🏆 Best model: {trainer.best_model_name}")
    
    return trainer

def run_prediction_interface():
    """
    Run the interactive prediction interface
    """
    print_header()
    
    # Load predictor
    predictor = StudentPredictor()
    
    if predictor.model is None:
        logger.error("❌ No model found. Please train first!")
        return
    
    print("\n📝 Enter student details for prediction:")
    print("-" * 40)
    print("💡 Based on your dataset columns (studytime, absences, G1, G2, failures)")
    print("-" * 40)
    
    while True:
        try:
            print("\n" + "─" * 40)
            
            # ⬇️ CHANGE THESE INPUT PROMPTS ⬇️
            studytime = float(input("📚 Study Time (1-4, 1=low, 4=high): "))
            absences = float(input("🏫 Number of Absences (0-93): "))
            G1 = float(input("📝 First Period Grade (0-20): "))
            G2 = float(input("📝 Second Period Grade (0-20): "))
            failures = float(input("❌ Past Failures (0-4): "))
            age = float(input("🎂 Age (15-22): "))
            
            # ⬇️ UPDATE VALIDATION CHECKS ⬇️
            # Validate inputs
            if not (1 <= studytime <= 4):
                print("❌ Study time should be between 1-4")
                continue
            if not (0 <= absences <= 93):
                print("❌ Absences should be between 0-93")
                continue
            if not (0 <= G1 <= 20):
                print("❌ G1 should be between 0-20")
                continue
            if not (0 <= G2 <= 20):
                print("❌ G2 should be between 0-20")
                continue
            if not (0 <= failures <= 4):
                print("❌ Failures should be between 0-4")
                continue
            if not (15 <= age <= 22):
                print("❌ Age should be between 15-22")
                continue
            
            # ⬇️ UPDATE PREDICTION CALL ⬇️
            # Make prediction with new parameters
            result = predictor.predict(studytime, absences, G1, G2, failures, age)
            
            if result:
                print("\n" + "="*50)
                print("🎯 PREDICTION RESULTS")
                print("="*50)
                
                # ⬇️ UPDATE OUTPUT DISPLAY ⬇️
                print(f"📊 Predicted Final Grade (G3): {result['prediction']}/20")
                print(f"📊 Percentage: {result['prediction_percentage']:.1f}%")
                print(f"🏆 Grade: {result['grade']}")
                print(f"📝 {result['emoji']} {result['interpretation']}")
                
                # Show input summary
                print("\n📋 Input Summary:")
                print(f"   Study Time: {studytime} (1-4 scale)")
                print(f"   Absences: {absences}")
                print(f"   First Period (G1): {G1}/20")
                print(f"   Second Period (G2): {G2}/20")
                print(f"   Past Failures: {failures}")
                print(f"   Age: {age}")
            
            # Ask for another prediction
            again = input("\n🔄 Make another prediction? (y/n): ").lower()
            if again != 'y':
                break
                
        except ValueError:
            print("❌ Please enter valid numbers!")
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
    
    # Show prediction history summary
    history = predictor.get_prediction_history()
    if history:
        print("\n📊 Prediction History Summary:")
        print("-" * 40)
        for i, pred in enumerate(history[-5:], 1):
            # ⬇️ UPDATE HISTORY DISPLAY ⬇️
            print(f"{i}. StudyTime={pred['input_data']['studytime']} → {pred['prediction']}/20 ({pred['prediction_percentage']:.1f}%)")
        print(f"\nTotal predictions: {len(history)}") 
    """
    Run the interactive prediction interface
    """
    print_header()
    
    # Load predictor
    predictor = StudentPredictor()
    
    if predictor.model is None:
        logger.error("❌ No model found. Please train first!")
        return
    
    print("\n📝 Enter student details for prediction:")
    print("-" * 40)
    
    while True:
        try:
            print("\n" + "─" * 40)
            study_hours = float(input("📚 Study Hours (1-15): "))
            attendance = float(input("👨‍🏫 Attendance % (50-100): "))
            prev_marks = float(input("📝 Previous Marks % (30-100): "))
            assignment = float(input("📋 Assignment Score % (40-100): "))
            
            # Validate inputs
            if not (1 <= study_hours <= 15):
                print("❌ Study hours should be between 1-15")
                continue
            if not (50 <= attendance <= 100):
                print("❌ Attendance should be between 50-100")
                continue
            if not (30 <= prev_marks <= 100):
                print("❌ Previous marks should be between 30-100")
                continue
            if not (40 <= assignment <= 100):
                print("❌ Assignment score should be between 40-100")
                continue
            
            # Make prediction
            result = predictor.predict(study_hours, attendance, prev_marks, assignment)
            
            if result:
                print("\n" + "="*50)
                print("🎯 PREDICTION RESULTS")
                print("="*50)
                print(f"📊 Predicted Final Marks: {result['prediction']}%")
                print(f"🏆 Grade: {result['grade']}")
                print(f"📝 {result['emoji']} {result['interpretation']}")
                
                # Show input summary
                print("\n📋 Input Summary:")
                print(f"   Study Hours: {study_hours} hours/week")
                print(f"   Attendance: {attendance}%")
                print(f"   Previous Marks: {prev_marks}%")
                print(f"   Assignment Score: {assignment}%")
            
            # Ask for another prediction
            again = input("\n🔄 Make another prediction? (y/n): ").lower()
            if again != 'y':
                break
                
        except ValueError:
            print("❌ Please enter valid numbers!")
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
    
    # Show prediction history summary
    history = predictor.get_prediction_history()
    if history:
        print("\n📊 Prediction History Summary:")
        print("-" * 40)
        for i, pred in enumerate(history[-5:], 1):
            print(f"{i}. {pred['input_data']['study_hours']}h → {pred['prediction']}% ({pred['grade']})")
        print(f"\nTotal predictions: {len(history)}")

def run_batch_prediction():
    """
    Run batch prediction on a CSV file
    """
    print_header()
    
    # Load predictor
    predictor = StudentPredictor()
    
    if predictor.model is None:
        logger.error("❌ No model found. Please train first!")
        return
    
    # Ask for input file
    file_path = input("📁 Enter CSV file path for batch prediction: ")
    
    try:
        # Load data
        df = pd.read_csv(file_path)
        
        # Check if required columns exist
        required_cols = ['study_hours', 'attendance', 'previous_marks', 'assignment_score']
        missing = [col for col in required_cols if col not in df.columns]
        
        if missing:
            logger.error(f"❌ Missing columns: {missing}")
            return
        
        # Make predictions
        results = predictor.predict_batch(df)
        
        if results is not None:
            print("\n✅ Batch prediction completed!")
            print(f"📊 Processed {len(results)} students")
            print("\n📋 First 5 predictions:")
            print(results.head())
            
            # Save results
            output_path = config.OUTPUTS_DIR / 'batch_predictions.csv'
            results.to_csv(output_path, index=False)
            print(f"\n💾 Results saved to: {output_path}")
            
    except FileNotFoundError:
        logger.error(f"❌ File not found: {file_path}")
    except Exception as e:
        logger.error(f"❌ Error: {e}")

def main():
    """
    Main application entry point
    """
    while True:
        print("\n" + "="*60)
        print("🎓 STUDENT PERFORMANCE PREDICTOR")
        print("="*60)
        print("\nSelect an option:")
        print("1. 📊 Train Models (First time setup)")
        print("2. 🎯 Make Single Prediction")
        print("3. 📁 Batch Prediction (CSV file)")
        print("4. ❌ Exit")
        print("="*60)
        
        choice = input("\nEnter your choice (1-4): ")
        
        if choice == '1':
            run_training_pipeline()
            input("\nPress Enter to continue...")
            
        elif choice == '2':
            run_prediction_interface()
            input("\nPress Enter to continue...")
            
        elif choice == '3':
            run_batch_prediction()
            input("\nPress Enter to continue...")
            
        elif choice == '4':
            print("\n👋 Thank you for using Student Performance Predictor!")
            print("📚 Keep learning and improving!\n")
            sys.exit(0)
            
        else:
            print("❌ Invalid choice! Please enter 1-4")

if __name__ == "__main__":
    main()