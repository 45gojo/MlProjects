import sys
import pandas as pd
import numpy as np
from src.exception import CustomException
from src.utils import load_object


class PredictPipeline:
    def __init__(self):
        pass
    
    def predict(self, features):
        try:
            model_path = 'artifact/model.pkl'
            preprocessor_path = 'artifact/preprocessor.pkl'
            
            model = load_object(file_path=model_path)
            preprocessor = load_object(file_path=preprocessor_path)
            
            # Print input features for debugging
            print("Input features before transformation:")
            print(features)
            
            # Handle unknown categories by replacing None/NaN with default values
            # Replace any None or NaN values with the most common value
            features = features.fillna('unknown')  # Fill NaN with 'unknown'
            
            # For categorical columns, ensure all values are strings
            categorical_columns = ['gender', 'race_ethnicity', 'parental_level_of_education', 
                                   'lunch', 'test_preparation_course']
            
            for col in categorical_columns:
                if col in features.columns:
                    # Convert to string and fill any None
                    features[col] = features[col].astype(str).fillna('unknown')
                    # Replace 'None' string with 'unknown'
                    features[col] = features[col].replace('None', 'unknown')
            
            print("Features after cleaning:")
            print(features)
            
            # Transform features using preprocessor
            data_scaled = preprocessor.transform(features)
            
            # Make prediction
            predictions = model.predict(data_scaled)
            
            return predictions
            
        except Exception as e:
            print(f"Error in prediction: {str(e)}")
            raise CustomException(e, sys)


class CustomData:
    def __init__(self,
            gender: str,
            race_ethnicity: str,
            parental_level_of_education: str,
            lunch: str,
            test_preparation_course: str,
            reading_score: int,
            writing_score: int
    ):  
        self.gender = gender if gender else 'unknown'
        self.race_ethnicity = race_ethnicity if race_ethnicity else 'unknown'
        self.parental_level_of_education = parental_level_of_education if parental_level_of_education else 'unknown'
        self.lunch = lunch if lunch else 'unknown'
        self.test_preparation_course = test_preparation_course if test_preparation_course else 'unknown'
        self.reading_score = reading_score
        self.writing_score = writing_score
    
    def get_data_as_data_frame(self):
        try:
            custom_data_input_dict = {
                "gender": [self.gender],
                "race_ethnicity": [self.race_ethnicity],
                "parental_level_of_education": [self.parental_level_of_education],
                "lunch": [self.lunch],
                "test_preparation_course": [self.test_preparation_course],
                "reading_score": [self.reading_score],
                "writing_score": [self.writing_score]
            }
            return pd.DataFrame(custom_data_input_dict)
         
        except Exception as e:
            raise CustomException(e, sys)