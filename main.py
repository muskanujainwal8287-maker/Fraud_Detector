import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from pyod.models.lof import LOF
from flask import Flask, request, jsonify
import joblib

data = pd.read_csv('creditcard.csv')

data['Normalized_Amount'] = StandardScaler().fit_transform(data['Amount'].values.reshape(-1, 1))
data = data.drop(['Time', 'Amount'], axis=1)

X = data.drop('Class', axis=1)
y = data['Class']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

sns.countplot(x='Class', data=data)
plt.title('Class Distribution')
plt.show()

correlation_matrix = data.corr()
plt.figure(figsize=(12, 9))
sns.heatmap(correlation_matrix, annot=False, cmap='coolwarm', linewidths=0.5)
plt.title('Correlation Matrix')
plt.show()

iso_forest = IsolationForest(contamination=0.01, random_state=42)
iso_forest.fit(X_train)
y_pred_test_iso = iso_forest.predict(X_test)
y_pred_test_iso = [1 if x == -1 else 0 for x in y_pred_test_iso]

print("Isolation Forest - Test Set")
print(classification_report(y_test, y_pred_test_iso))
print(f"AUC-ROC: {roc_auc_score(y_test, y_pred_test_iso)}")
print("Please Wait Calculating Parameters For Random Forest ....... ")

rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

print("Random Forest - Test Set")
print(classification_report(y_test, y_pred_rf))
print(f"AUC-ROC: {roc_auc_score(y_test, y_pred_rf)}")

lof = LOF(contamination=0.01)
lof.fit(X_train)
y_pred_test_lof = lof.predict(X_test)

print("LOF - Test Set")
print(classification_report(y_test, y_pred_test_lof))
print(f"AUC-ROC: {roc_auc_score(y_test, y_pred_test_lof)}")

from sklearn.model_selection import GridSearchCV

param_grid = {
    'n_estimators': [50, 100, 200],
    'max_features': ['auto', 'sqrt', 'log2'],
    'max_depth': [None, 10, 20, 30],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, cv=3, n_jobs=-1, verbose=2)
grid_search.fit(X_train, y_train)
best_rf = grid_search.best_estimator_

y_pred_best_rf = best_rf.predict(X_test)
print("Best Random Forest - Test Set")
print(classification_report(y_test, y_pred_best_rf))
print(f"AUC-ROC: {roc_auc_score(y_test, y_pred_best_rf)}")

joblib.dump(best_rf, 'best_rf_model.pkl')

app = Flask(__name__)

model = joblib.load('best_rf_model.pkl')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json(force=True)
    prediction = model.predict([data['features']])
    output = {'prediction': int(prediction[0])}
    return jsonify(output)

if __name__ == '__main__':
    app.run(debug=True)
