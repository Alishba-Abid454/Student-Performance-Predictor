"""
Configuration settings for the Student Performance Predictor
"""

import os
from pathlib import Path  
""" for path handling"""

# Project paths
BASE_DIR = Path(__file__).parent
""" If config.py is at D:/Student-Performance-Predictor/config.py, then BASE_DIR = D:/Student-Performance-Predictor"""
DATA_DIR = BASE_DIR / 'data'
MODELS_DIR = BASE_DIR / 'models'
OUTPUTS_DIR = BASE_DIR / 'outputs'

# Create directories if they don't exist else throw error
for dir_path in [DATA_DIR, MODELS_DIR, OUTPUTS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# File paths
DATASET_PATH = DATA_DIR / 'student_data.csv'  # Primary dataset
BACKUP_DATASET_PATH = DATA_DIR / 'student_data_backup.csv'

# Model parameters
MODEL_PARAMS = {
    'random_forest': {
        'n_estimators': 100,
        'max_depth': None,
        'min_samples_split': 2,
        'random_state': 42
    },
    'linear_regression': {
        'fit_intercept': True
    }
}
"""
n_estimators - Number of decision trees in the forest
max_depth - How deep each tree can grow(None= unlimited)
min_samples_split - Minimum samples needed to split a node
random_state - Same result everytime you run
fit_intercept - Whether to calculate the y-intercept (bias term)
"""

# Training parameters
TEST_SIZE = 0.2
RANDOM_STATE = 42
VALIDATION_SIZE = 0.2
"""20% of training data goes to validation"""

# Feature columns
FEATURES = [
    'studytime',      # Study time (1-4)
    'absences',       # Absences count
    'G1',            # First period grade
    'G2',            # Second period grade
    'age',           # Student age
    'traveltime',    # Travel time
    'failures',      # Past failures
    'Medu',          # Mother's education
    'Fedu',          # Father's education
    'famrel',        # Family relationships
    'freetime',      # Free time
    'goout',         # Going out
    'health',        # Health status
    # Add more numerical features if you want
]
TARGET = 'G3'

KEY_FEATURES = [
    'studytime',
    'absences',
    'G1',
    'G2',
    'failures',
    'age'
]
# Output settings
PREDICTION_INTERPRETATION = {
    'excellent': (80, 100, '🏆 Excellent! Outstanding performance!'),
    'good': (70, 79, '👍 Good performance! Keep it up!'),
    'average': (60, 69, '📖 Average. Room for improvement.'),
    'needs_improvement': (0, 59, '⚠️ Needs significant improvement.'),
}

# Visualization settings
VIZ_STYLE = 'seaborn-v0_8-darkgrid'
VIZ_COLORS = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D']