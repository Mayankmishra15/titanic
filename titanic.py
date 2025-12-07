# Import essential libraries
import pandas as pd # Data handling
import seaborn as sns # Built-in Titanic dataset and plots
import matplotlib.pyplot as plt # Plotting
from sklearn.model_selection import train_test_split # Splitting data
from sklearn.linear_model import LogisticRegression # Our model
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
# Load Titanic dataset from seaborn
df = sns.load_dataset('titanic')
# Display the first few rows
print(df.head())
# Check for missing values
print(df.isnull().sum())        
# Drop rows with missing values for simplicity
df = df.dropna()    
# Select features and target variable
features = ['pclass', 'age', 'sibsp', 'parch', 'fare']
X = df[features]
y = df['survived']      
# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)   
# Initialize and train the Logistic Regression model
model = LogisticRegression(max_iter=200)    
model.fit(X_train, y_train)
# Make predictions on the test set      
y_pred = model.predict(X_test)    
# Evaluate the model
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))  
# Visualize the confusion matrix
plt.figure(figsize=(8,6))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()          
