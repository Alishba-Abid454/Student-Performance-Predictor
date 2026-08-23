"""
Data loading and preprocessing module
"""

import pandas as pd
import numpy as np
from pathlib import Path
import config
import logging      #For displaying informative messages (info, warnings, errors)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataLoader:
    def __init__(self, data_path=None):
        """
        Initialize DataLoader with path to data file
        Args:
            data_path: Path to CSV file. If None, uses config.DATASET_PATH
        """
        self.data_path = data_path or config.DATASET_PATH
        self.data = None
        self.X = None #Creates a variable to store features (input variables)
        #features are the columns 'study_hours' etc
        self.y = None #Creates a variable to store the target('final_marks')
        
    def load_data(self):
        """
        Load data from CSV file
        """
        logger.info(f"Loading data from {self.data_path}")
        
        try:
            self.data = pd.read_csv(self.data_path)
            logger.info(f"✅ Data loaded successfully! Shape: {self.data.shape}")
            return self.data
        except FileNotFoundError:      #Catches the specific error when file doesn't exist
            logger.warning("⚠️ Dataset not found. Generating synthetic data...")
            self.generate_synthetic_data() #Its a function created below.Calls the method to create fake/synthetic data
            return self.data
        except Exception as e: #Catches ANY other exception
            logger.error(f"❌ Error loading data: {e}")
            raise
    
    def generate_synthetic_data(self):
        """
        Generate synthetic student data if real dataset is not available
        """
        logger.info("Generating synthetic student performance data...")
        
        np.random.seed(42)
        n_students = 1000
            # Generate all columns matching your dataset
        data = {
            'school': np.random.choice(['GP', 'MS'], n_students),
            'sex': np.random.choice(['F', 'M'], n_students),
            'age': np.random.randint(15, 22, n_students),
            'address': np.random.choice(['U', 'R'], n_students),
            'famsize': np.random.choice(['LE3', 'GT3'], n_students),
            'Pstatus': np.random.choice(['T', 'A'], n_students),
            'Medu': np.random.randint(0, 5, n_students),
            'Fedu': np.random.randint(0, 5, n_students),
            'Mjob': np.random.choice(['teacher', 'health', 'services', 'at_home', 'other'], n_students),
            'Fjob': np.random.choice(['teacher', 'health', 'services', 'at_home', 'other'], n_students),
            'reason': np.random.choice(['course', 'home', 'reputation', 'other'], n_students),
            'guardian': np.random.choice(['mother', 'father', 'other'], n_students),
            'traveltime': np.random.randint(1, 5, n_students),
            'studytime': np.random.randint(1, 5, n_students),
            'failures': np.random.randint(0, 4, n_students),
            'schoolsup': np.random.choice(['yes', 'no'], n_students),
            'famsup': np.random.choice(['yes', 'no'], n_students),
            'paid': np.random.choice(['yes', 'no'], n_students),
            'activities': np.random.choice(['yes', 'no'], n_students),
            'nursery': np.random.choice(['yes', 'no'], n_students),
            'higher': np.random.choice(['yes', 'no'], n_students),
            'internet': np.random.choice(['yes', 'no'], n_students),
            'romantic': np.random.choice(['yes', 'no'], n_students),
            'famrel': np.random.randint(1, 6, n_students),
            'freetime': np.random.randint(1, 6, n_students),
            'goout': np.random.randint(1, 6, n_students),
            'Dalc': np.random.randint(1, 6, n_students),
            'Walc': np.random.randint(1, 6, n_students),
            'health': np.random.randint(1, 6, n_students),
            'absences': np.random.randint(0, 40, n_students),
            'G1': np.random.randint(0, 21, n_students),
            'G2': np.random.randint(0, 21, n_students),
        }
    
        # Generate G3 (final grade) based on G1, G2, studytime, absences, failures
        G3 = (
            0.4 * data['G2'] +          # G2 is the strongest predictor
            0.3 * data['G1'] +          # G1 is also important
            0.1 * data['studytime'] * 3 + # Study time helps
            -0.1 * data['absences'] * 0.3 - # Absences hurt
            -0.1 * data['failures'] * 2   # Past failures hurt
        )
        G3 = np.clip(G3, 0, 20).round(1)
        data['G3'] = G3
        
        self.data = pd.DataFrame(data)
        
        # Save the synthetic data
        self.data.to_csv(self.data_path, index=False)
        logger.info(f"✅ Synthetic data generated and saved to {self.data_path}")
        
        return self.data
    
    def explore_data(self):
        """
        Perform basic data exploration
        """
        #check if data loads ? if not then loads.
        if self.data is None:
            self.load_data()
        
        logger.info("\n" + "="*50)
        logger.info("📊 DATA EXPLORATION")
        logger.info("="*50)
        
        # Basic info
        print("\n📋 Data Overview:")
        print(f"Shape: {self.data.shape}")
        print(f"Columns: {self.data.columns.tolist()}")  # list of common names
        
        print("\n📊 First 5 rows:")
        print(self.data.head())
        
        print("\n📈 Statistical Summary:")
        print(self.data.describe())
        
        print("\n🔍 Missing Values:")
        print(self.data.isnull().sum())
        
        print("\n📊 Data Types:")
        print(self.data.dtypes)
        
        # Correlation (Shows correlations with the target variable)
        print("\n🔗 Correlation with target (Numerical columns only):")
        numerical_data = self.data.select_dtypes(include=['int64', 'float64'])
        
        if 'final_marks' in numerical_data.columns:
            correlations = numerical_data.corr()['final_marks'].sort_values(ascending=False)
            print(correlations)
        elif 'G3' in numerical_data.columns:
            correlations = numerical_data.corr()['G3'].sort_values(ascending=False)
            print(correlations)
        else:
            print("⚠️ Target column not found in numerical data")
        
        # Show categorical columns info
        categorical_cols = self.data.select_dtypes(include=['object']).columns
        if len(categorical_cols) > 0:
            print(f"\n📋 Categorical Columns: {categorical_cols.tolist()}")
            for col in categorical_cols:
                print(f"   {col}: {self.data[col].unique()[:5]}...")
        
        return self.data
    
    def preprocess_data(self, target_col=None):
        """
        Preprocess data for ML
        """
        if self.data is None:
            self.load_data()

        self.map_categorical_columns()

        target = target_col or config.TARGET #Sets the target column name
        
        # Check if target exists
        if target not in self.data.columns:
            logger.error(f"❌ Target column '{target}' not found!")
            raise ValueError(f"Target column '{target}' not found")
        
        # Separate features and target
        #If target is 'final_marks', features = ['study_hours', 'attendance', ...]
        numerical_cols = self.data.select_dtypes(include=['int64', 'float64']).columns
        features = [col for col in numerical_cols if col != target]

        #split data into X and Y
        self.X = self.data[features]
        self.y = self.data[target]
        
        logger.info(f"✅ Features shape: {self.X.shape}")
        logger.info(f"✅ Target shape: {self.y.shape}")
        logger.info(f"✅ Feature columns: {features}")
        
        return self.X, self.y

    # Add this new method to the DataLoader class in data_loader.py

    def map_categorical_columns(self):
        """
        Convert categorical columns to numerical values
        """
        if self.data is None:
            self.load_data()
    
    # Map binary categorical columns (yes/no)
        binary_map = {'yes': 1, 'no': 0}
        binary_cols = ['schoolsup', 'famsup', 'paid', 'activities', 
                    'nursery', 'higher', 'internet', 'romantic']
        
        for col in binary_cols:
            if col in self.data.columns:
                self.data[col] = self.data[col].map(binary_map)
        
        # Map gender
        if 'sex' in self.data.columns:
            self.data['sex'] = self.data['sex'].map({'F': 0, 'M': 1})
        
        # Map address
        if 'address' in self.data.columns:
            self.data['address'] = self.data['address'].map({'U': 1, 'R': 0})
        
        # Map family size
        if 'famsize' in self.data.columns:
            self.data['famsize'] = self.data['famsize'].map({'LE3': 0, 'GT3': 1})
        
        # Map parent status
        if 'Pstatus' in self.data.columns:
            self.data['Pstatus'] = self.data['Pstatus'].map({'T': 1, 'A': 0})
        
        # Map categorical columns with multiple categories
        # You can expand this as needed
        job_map = {'teacher': 1, 'health': 2, 'services': 3, 'at_home': 4, 'other': 0}
        for col in ['Mjob', 'Fjob']:
            if col in self.data.columns:
                self.data[col] = self.data[col].map(job_map).fillna(0)
        
        reason_map = {'course': 1, 'home': 2, 'reputation': 3, 'other': 0}
        if 'reason' in self.data.columns:
            self.data['reason'] = self.data['reason'].map(reason_map).fillna(0)
        
        guardian_map = {'mother': 1, 'father': 2, 'other': 0}
        if 'guardian' in self.data.columns:
            self.data['guardian'] = self.data['guardian'].map(guardian_map).fillna(0)
        
        logger.info("✅ Categorical columns mapped to numerical values")
        return self.data

# Standalone test (This code only runs if you execute this file directly)
if __name__ == "__main__":
    # Test the DataLoader
    loader = DataLoader()
    data = loader.load_data()
    loader.explore_data()
    X, y = loader.preprocess_data()