📊 Loan Approval Prediction using Machine Learning

📌 Project Overview
This project focuses on building a Machine Learning classification system to predict whether a loan will be approved or not based on applicant details. 
Multiple ML models are implemented and compared to identify the best-performing algorithm using accuracy metrics and visualizations.

🎯 Objectives
Perform data preprocessing and exploratory data analysis (EDA)
Apply multiple ML classification models
Compare model performance using accuracy scores
Visualize results for better interpretability

🗂 Dataset Information
Type: Structured dataset
Source: Kaggle (Loan Prediction Dataset)
Target Variable: Loan_Status
Features:
Gender, Marital Status, Education, Income, Loan Amount, Credit History, Property Area, etc.

⚙️ Technologies Used
Programming Language: Python

Libraries & Tools:
Pandas
NumPy
Matplotlib
Scikit-learn

🧪 Data Preprocessing
Removed irrelevant column (Loan_ID)
Handled missing values:
Categorical → Mode
Numerical → Median
Encoded categorical variables using Label Encoding
Feature scaling using StandardScaler
Train-test split (70% training, 30% testing)

🤖 Machine Learning Models Implemented
Logistic Regression
K-Nearest Neighbors (KNN)
Decision Tree Classifier
Random Forest Classifier

📈 Model Evaluation
Each model was evaluated using:
Accuracy Score (%)
Confusion Matrix
Classification Report (Precision, Recall, F1-score)
A bar chart visualization was used to compare model accuracies.

🏆 Results
Tree-based and ensemble models demonstrated better performance on the dataset, highlighting their effectiveness in handling structured financial data.

📊 Visualization
Accuracy comparison bar chart
Confusion matrices for model evaluation

🚀 Future Enhancements
Hyperparameter tuning for better performance
Use of advanced models (XGBoost, Gradient Boosting)
Deployment using Flask or Streamlit
Real-time loan prediction system

📁 Project Structure
📦 Loan-Approval-Prediction
 ┣ 📜 loan-train.csv
 ┣ 📜 loan_prediction.py
 ┣ 📜 README.md
 ┗ 📊 accuracy_comparison.png

▶️ How to Run the Project
pip install pandas numpy matplotlib scikit-learn
python loan_prediction.py

📚 References
Scikit-learn Documentation
Kaggle Loan Prediction Dataset
Python Official Documentation

🙌 Author
Nitish Raj
B.Tech CSE (Data Science)
Lovely Professional University
