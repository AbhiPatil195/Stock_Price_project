from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV
import joblib
import numpy as np

class ModelTrainer:
    def __init__(self, X_train, y_train, X_test, y_test):
        self.X_train = X_train
        self.y_train = y_train
        self.X_test = X_test
        self.y_test = y_test
        self.models = {}
        
    def train_models(self):
        """
        Train multiple models and store them
        """
        # Define models and their parameters
        models = {
            'Logistic Regression': {
                'model': LogisticRegression(),
                'params': {
                    'C': [0.01, 0.1, 1, 10],
                    'penalty': ['l1', 'l2']
                }
            },
            'Random Forest': {
                'model': RandomForestClassifier(),
                'params': {
                    'n_estimators': [50, 100, 200],
                    'max_depth': [None, 10, 20, 30]
                }
            },
            'Gradient Boosting': {
                'model': GradientBoostingClassifier(),
                'params': {
                    'n_estimators': [50, 100, 200],
                    'learning_rate': [0.01, 0.1, 0.5]
                }
            }
        }
        
        # Train and evaluate each model
        for name, model_info in models.items():
            print(f"\nTraining {name}...")
            
            # Grid search for best parameters
            grid_search = GridSearchCV(
                model_info['model'],
                model_info['params'],
                cv=5,
                scoring='accuracy',
                n_jobs=-1
            )
            
            grid_search.fit(self.X_train, self.y_train)
            
            # Best model
            best_model = grid_search.best_estimator_
            
            # Evaluate on test set
            y_pred = best_model.predict(self.X_test)
            
            # Save model
            self.models[name] = {
                'model': best_model,
                'accuracy': accuracy_score(self.y_test, y_pred),
                'report': classification_report(self.y_test, y_pred),
                'confusion_matrix': confusion_matrix(self.y_test, y_pred)
            }
            
            print(f"Best parameters: {grid_search.best_params_}")
            print(f"Test accuracy: {self.models[name]['accuracy']:.4f}")
            print(f"Classification report:\n{self.models[name]['report']}")
            
    def save_best_model(self, model_name, file_path):
        """
        Save the best performing model
        """
        best_model_name = max(self.models, key=lambda k: self.models[k]['accuracy'])
        if model_name:
            best_model_name = model_name
            
        best_model = self.models[best_model_name]['model']
        joblib.dump(best_model, file_path)
        print(f"\nBest model ({best_model_name}) saved to {file_path}")
        
    def get_model_performance(self):
        """
        Return performance metrics of all trained models
        """
        return {name: {
            'accuracy': model['accuracy'],
            'report': model['report']
        } for name, model in self.models.items()}
