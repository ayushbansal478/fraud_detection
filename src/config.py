from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "Train_Dataset__.xlsx"

DROP_COLS = ["ID", "ID_Days", "Own_House_Age"]

NUMERIC_CONVERT_COLS = [
    "Client_Income", "Credit_Amount", "Loan_Annuity", "Age_Days",
    "Employed_Days", "Registration_Days", "Application_Process_Day",
    "Application_Process_Hour", "Phone_Change", "Score_Source_3"
]

FEATURES = [
    "Client_Income",
    "Employed_Days",
    "Score_Source_2",
    "Debt_to_Income_Ratio",
    "Employed_Years",
    "Age_Years",
]

TARGET = "Default"
TEST_SIZE = 0.3
RANDOM_STATE = 123
