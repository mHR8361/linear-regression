# Linear Regression on Student Loan Data

A modular Python implementation of **Linear Regression** trained and evaluated on student loan data (`student_loan_train.csv` and `student_loan_test.csv`), separating model definition, training, and error metrics (**MAE** and **MSE**) into dedicated modules.

## Project Structure

```text
linear-regression/
├── Model_Define.py          # Linear regression model definition
├── Train_Data.py            # Training pipeline on student_loan_train.csv
├── Mae.py                   # Mean Absolute Error (MAE) evaluation
├── Mse.py                   # Mean Squared Error (MSE) evaluation
├── student_loan_train.csv   # Training dataset
├── student_loan_test.csv    # Test dataset
└── README.md
```

## Tech Stack

- **Python 3**
- **NumPy / Pandas / Scikit-learn**

## Getting Started

```bash
git clone https://github.com/mHR8361/linear-regression.git
cd linear-regression
python Train_Data.py
```
