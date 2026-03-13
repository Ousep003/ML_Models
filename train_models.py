import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

# Create models directory if it doesn't exist
if not os.path.exists('models'):
    os.makedirs('models')

# 1. Load Data (Assumes file is in data/ folder)
df = pd.read_csv('data/winequality-red.csv')
X = df.drop('quality', axis=1)
y_reg = df['quality'] 
y_clf = (df['quality'] >= 7).astype(int) 

# 2. Split and Scale
X_train, X_test, y_train_reg, y_test_reg = train_test_split(X, y_reg, test_size=0.2, random_state=42)
_, _, y_train_clf, y_test_clf = train_test_split(X, y_clf, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
joblib.dump(scaler, 'models/scaler.pkl')

# --- Train and Save 5 Models ---
# 1. Linear Regression (Simple - using Alcohol)
model_lr = LinearRegression().fit(X_train[['alcohol']], y_train_reg)
joblib.dump(model_lr, 'models/linear_reg.pkl')

# 2. Multiple Linear Regression
model_mlr = LinearRegression().fit(X_train, y_train_reg)
joblib.dump(model_mlr, 'models/multiple_reg.pkl')

# 3. Polynomial Regression
poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X_train[['alcohol']])
model_pr = LinearRegression().fit(X_poly, y_train_reg)
joblib.dump(model_pr, 'models/poly_reg.pkl')
joblib.dump(poly, 'models/poly_features.pkl')

# 4. Logistic Regression
model_log = LogisticRegression(max_iter=1000).fit(X_train_scaled, y_train_clf)
joblib.dump(model_log, 'models/logistic_clf.pkl')

# 5. KNN
model_knn = KNeighborsClassifier(n_neighbors=5).fit(X_train_scaled, y_train_clf)
joblib.dump(model_knn, 'models/knn_clf.pkl')

print("Success: All 5 models saved in /models folder!")

from sklearn.metrics import r2_score, accuracy_score

# Dictionary to store all metrics
metrics = {}

# 1. Linear Regression Accuracy (R2 Score)
y_pred_lr = model_lr.predict(X_test[['alcohol']])
metrics['Linear Regression'] = r2_score(y_test_reg, y_pred_lr)

# 2. Multiple Linear Regression Accuracy (R2 Score)
y_pred_mlr = model_mlr.predict(X_test)
metrics['Multiple Regression'] = r2_score(y_test_reg, y_pred_mlr)

# 3. Polynomial Regression Accuracy (R2 Score)
X_test_poly = poly.transform(X_test[['alcohol']])
y_pred_pr = model_pr.predict(X_test_poly)
metrics['Polynomial Regression'] = r2_score(y_test_reg, y_pred_pr)

# 4. Logistic Regression Accuracy
X_test_scaled = scaler.transform(X_test)
y_pred_log = model_log.predict(X_test_scaled)
metrics['Logistic Regression'] = accuracy_score(y_test_clf, y_pred_log)

# 5. KNN Accuracy
y_pred_knn = model_knn.predict(X_test_scaled)
metrics['KNN'] = accuracy_score(y_test_clf, y_pred_knn)

# Save the metrics dictionary
joblib.dump(metrics, 'models/metrics.pkl')