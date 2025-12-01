import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib
from custom_method import ThresholdClassifier

print("Libraries Imported Successfully")
test = pd.read_csv('../Resources/Paitients_Files_Test.csv')
train = pd.read_csv('../Resources/Paitients_Files_Train.csv')
print("Data Imported Successfully")

train['Sepssis'].replace({'Positive':1,'Negative':0},inplace=True)
train.drop('ID',axis=1,inplace=True)

y = train['Sepssis']
X = train.drop('Sepssis',axis=1)

train_X, test_X, train_y, test_y = train_test_split(X, y, test_size=0.2, random_state=42)
    
pipeline = Pipeline(
    steps = [
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', StandardScaler()),
        ('Balanced_Sampling', RandomUnderSampler()),
        ('model', ThresholdClassifier(model=LogisticRegression(), threshold=0.45))
    ]
)

pipeline.fit(train_X,train_y)

predict_train = pipeline.predict(train_X)
predict_test = pipeline.predict(test_X)

print("Accuracy - Train Set: ", accuracy_score(train_y, predict_train))
print("Accuracy - Test Set: ", accuracy_score(test_y, predict_test))

print("Confusion Matrix - Train Set: \n", confusion_matrix(train_y, predict_train))
print("Confusion Matrix - Test Set: \n", confusion_matrix(test_y, predict_test))

print("Classification Report - Train Set: \n", classification_report(train_y, predict_train))
print("Classification Report - Test Set: \n", classification_report(test_y, predict_test))

test_preditions = pipeline.predict(test.drop('ID',axis=1)) 

print("Final Test Predictions:")
print(test_preditions)