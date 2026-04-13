import os 
import sys
from dataclasses import dataclass

from sklearn.ensemble import (
    AdaBoostRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor
)
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import RandomizedSearchCV
from xgboost import XGBRegressor

from src.exception import CustomException
from src.logger import logging

from src.utils import save_object, evaluate_model


@dataclass
class ModelTrainerConfig:
    trained_model_filepath = os.path.join('artifact', 'model.pkl')


class ModelTrainer:
    def __init__(self):
        self.config = ModelTrainerConfig()

    def initiate_model_trainer(self, train_array, test_array, use_hyperparameter_tuning=True):
        try:
            logging.info("Splitting data")

            X_train, X_test, y_train, y_test = (
                train_array[:, :-1],
                test_array[:, :-1],
                train_array[:, -1],
                test_array[:, -1]
            )

            # Define models with their hyperparameter grids for tuning
            models_with_params = {
                "LinearRegression": {
                    "model": LinearRegression(),
                    "params": {
                        'fit_intercept': [True, False],
                        'positive': [True, False]
                    }
                },
                "DecisionTree": {
                    "model": DecisionTreeRegressor(),
                    "params": {
                        'max_depth': [None, 5, 10, 15, 20],
                        'min_samples_split': [2, 5, 10],
                        'min_samples_leaf': [1, 2, 4]
                    }
                },
                "RandomForest": {
                    "model": RandomForestRegressor(),
                    "params": {
                        'n_estimators': [50, 100, 200],
                        'max_depth': [None, 10, 20, 30],
                        'min_samples_split': [2, 5, 10],
                        'min_samples_leaf': [1, 2, 4]
                    }
                },
                "GradientBoosting": {
                    "model": GradientBoostingRegressor(),
                    "params": {
                        'n_estimators': [50, 100, 200],
                        'learning_rate': [0.01, 0.05, 0.1, 0.2],
                        'max_depth': [3, 5, 7, 9],
                        'subsample': [0.8, 0.9, 1.0]
                    }
                },
                "AdaBoost": {
                    "model": AdaBoostRegressor(),
                    "params": {
                        'n_estimators': [50, 100, 200],
                        'learning_rate': [0.01, 0.05, 0.1, 0.5, 1.0]
                    }
                },
                "KNN": {
                    "model": KNeighborsRegressor(),
                    "params": {
                        'n_neighbors': [3, 5, 7, 9, 11, 15],
                        'weights': ['uniform', 'distance'],
                        'p': [1, 2]
                    }
                },
                "XGBoost": {
                    "model": XGBRegressor(),
                    "params": {
                        'n_estimators': [50, 100, 200],
                        'learning_rate': [0.01, 0.05, 0.1, 0.2],
                        'max_depth': [3, 5, 7, 9],
                        'subsample': [0.6, 0.8, 1.0]
                    }
                }
            }

            # Simple models dictionary (your original)
            models = {
                "LinearRegression": LinearRegression(),
                "DecisionTree": DecisionTreeRegressor(),
                "RandomForest": RandomForestRegressor(),
                "GradientBoosting": GradientBoostingRegressor(),
                "AdaBoost": AdaBoostRegressor(),
                "KNN": KNeighborsRegressor(),
                "XGBoost": XGBRegressor()
            }

            if use_hyperparameter_tuning:
                logging.info("Using hyperparameter tuning for models")
                model_report = {}
                best_models = {}
                
                for model_name, model_config in models_with_params.items():
                    try:
                        logging.info(f"Tuning {model_name}...")
                        
                        base_model = model_config["model"]
                        param_grid = model_config["params"]
                        
                        # For LinearRegression, use original (no tuning needed)
                        if model_name == "LinearRegression" or not param_grid:
                            base_model.fit(X_train, y_train)
                            y_pred = base_model.predict(X_test)
                            score = r2_score(y_test, y_pred)
                            model_report[model_name] = score
                            best_models[model_name] = base_model
                            continue
                        
                        # Randomized Search for hyperparameter tuning
                        random_search = RandomizedSearchCV(
                            estimator=base_model,
                            param_distributions=param_grid,
                            n_iter=30,  # Number of combinations to try
                            cv=5,
                            scoring='r2',
                            n_jobs=-1,
                            random_state=42,
                            verbose=0
                        )
                        
                        random_search.fit(X_train, y_train)
                        best_model = random_search.best_estimator_
                        y_pred = best_model.predict(X_test)
                        score = r2_score(y_test, y_pred)
                        
                        model_report[model_name] = score
                        best_models[model_name] = best_model
                        
                        logging.info(f"{model_name} best params: {random_search.best_params_}")
                        logging.info(f"{model_name} score: {score:.4f}")
                        
                    except Exception as e:
                        logging.warning(f"Could not tune {model_name}: {str(e)}")
                        # Fallback to original model
                        models[model_name].fit(X_train, y_train)
                        y_pred = models[model_name].predict(X_test)
                        score = r2_score(y_test, y_pred)
                        model_report[model_name] = score
                        best_models[model_name] = models[model_name]
                
                # Get best model from tuned models
                best_score = max(model_report.values())
                best_model_name = list(model_report.keys())[list(model_report.values()).index(best_score)]
                best_model = best_models[best_model_name]
                
            else:
                # Your original logic without tuning
                logging.info("Using original evaluation without hyperparameter tuning")
                model_report = evaluate_model(
                    X_train=X_train,
                    y_train=y_train,
                    X_test=X_test,
                    y_test=y_test,
                    models=models
                )
                
                best_score = max(model_report.values())
                best_model_name = list(model_report.keys())[list(model_report.values()).index(best_score)]
                best_model = models[best_model_name]

            if best_score < 0.6:
                raise CustomException("No good model found (score < 0.6)")

            logging.info(f"Best model: {best_model_name} | Score: {best_score}")

            save_object(
                file_path=self.config.trained_model_filepath,
                obj=best_model
            )

            y_pred = best_model.predict(X_test)
            r2 = r2_score(y_test, y_pred)

            return model_report, r2

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    from src.components.data_ingestion import DataIngestion
    from src.components.data_transformation import DataTransformation

    ingestion = DataIngestion()
    train_path, test_path = ingestion.initiate_data_ingestion()

    transformation = DataTransformation()
    train_array, test_array, _ = transformation.initiate_data_transformation(train_path, test_path)

    trainer = ModelTrainer()
    
    # Set use_hyperparameter_tuning=False to use your original logic without tuning
    # Set use_hyperparameter_tuning=True to use hyperparameter tuning
    model_report, r2 = trainer.initiate_model_trainer(train_array, test_array, use_hyperparameter_tuning=True)
    
    print("\nModel Performance Report:")
    for model_name, score in sorted(model_report.items(), key=lambda x: x[1], reverse=True):
        print(f"{model_name}: {score:.4f}")
    print(f"\nBest Model R2 Score: {r2:.4f}")