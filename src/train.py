import pandas as pd
import numpy as np
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


pipeline = Pipeline(
    [
        ("Standardscaler", StandardScaler()),
        ("LinearRegression", LinearRegression()),
    ]
)

df = pd.read_csv("Data/raw/student_dataset_10000_rows.csv")

X = df.drop(['exam_score', 'placement_status'], axis=1)
Y = df['exam_score']

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

pipeline.fit(X_train, Y_train)
Y_pred = pipeline.predict(X_test)

from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
mae = mean_absolute_error(Y_test, Y_pred)
rmse = root_mean_squared_error(Y_test, Y_pred)
r2 = r2_score(Y_test, Y_pred)
print("Mean Absolute Error:", mae)
print("Root Mean Squared Error:", rmse)
print("R-squared:", r2)
print('\n')
lr_model = pipeline.named_steps['LinearRegression']

for feature, coef in zip(X.columns, lr_model.coef_):
    print(f"{feature}: {coef}")

joblib.dump(Pipeline, "student_score_model.joblib")


