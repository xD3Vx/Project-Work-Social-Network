# Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

# STEP 1: Read the input dataset from Dataiku
# 'social_ads' is the name of your input dataset
df = dataiku.Dataset("social_ads").get_dataframe()

# STEP 2: Feature selection
X = df[['Age', 'EstimatedSalary']]
y = df['Purchased']

# STEP 3: Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# STEP 4: Standardize the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# STEP 5: Train the KNN model
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train_scaled, y_train)

# STEP 6: Predict on full dataset
df['Predicted_Purchase'] = model.predict(scaler.transform(X))

# STEP 7: Write the output dataset
output = dataiku.Dataset("social_ads_with_prediction")
output.write_with_schema(df)

