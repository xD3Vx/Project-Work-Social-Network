# Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
import dataiku

# STEP 1: Read input dataset
df = dataiku.Dataset("social_ads").get_dataframe()

# STEP 2: Feature selection with correct column names
X = df[['Age', 'Estimated Salary']]
y = df['Purchased']

# STEP 3: Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# STEP 4: Standardization
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# STEP 5: Model training
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train_scaled, y_train)

# STEP 6: Predict on full data
df['Predicted_Purchase'] = model.predict(scaler.transform(X))

# STEP 7: Output
output = dataiku.Dataset("social_ads_with_prediction")  # Replace with your actual output name
output.write_with_schema(df)
