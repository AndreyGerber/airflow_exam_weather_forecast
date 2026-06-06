import os
import pandas as pd
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.datasets import Dataset

# ML Imports
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from joblib import dump

# Define the input Dataset this DAG is waiting for (matches Step 2 output)
CLEAN_FULL_DATA = Dataset('file://app/clean_data/fulldata.csv')

# ==========================================
# ML DATA PREPARATION & PROCESSING
# ==========================================
def prepare_data(path_to_data='/app/clean_data/fulldata.csv'):
    if not os.path.exists(path_to_data):
        raise FileNotFoundError(f"Data file not found: {path_to_data}")
        
    df = pd.read_csv(path_to_data)
    df = df.sort_values(['city', 'date'], ascending=True)

    dfs = []
    for c in df['city'].unique():
        df_temp = df[df['city'] == c].copy()
        
        # Creating target variable (shifted by 1 as required)
        df_temp.loc[:, 'target'] = df_temp['temperature'].shift(1)

        # Creating features (shifted m-1 to m-9)
        for i in range(1, 10):
            df_temp.loc[:, 'temp_m-{}'.format(i)] = df_temp['temperature'].shift(-i)

        df_temp = df_temp.dropna()
        dfs.append(df_temp)

    if not dfs or sum(len(x) for x in dfs) == 0:
        raise ValueError("Not enough continuous historical observations available to build ML features yet.")
        
    df_final = pd.concat(dfs, axis=0, ignore_index=False)
    df_final = df_final.drop(['date'], axis=1)
    df_final = pd.get_dummies(df_final)

    features = df_final.drop(['target'], axis=1)
    target = df_final['target']

    return features, target


def compute_model_score(model, X, y):
    # Dynamically set folds based on data size (min 2, max 3)
    cv_folds = min(3, len(X))
    if cv_folds < 2:
        return -999999.0  # Fallback dummy score until enough data arrives
        
    cross_validation = cross_val_score(
        model, X, y, cv=cv_folds, scoring='neg_mean_squared_error'
    )
    return float(cross_validation.mean())


# Worker function for parallel task execution
def train_and_score_worker(model_type, **kwargs):
    try:
        X, y = prepare_data('/app/clean_data/fulldata.csv')
    except ValueError as e:
        print(f"Skipping training row preparation: {str(e)}")
        return -999999.0  # Safe score placeholder until 15 observations accumulate

    if model_type == 'lr':
        model = LinearRegression()
    elif model_type == 'dt':
        model = DecisionTreeRegressor(max_depth=5, min_samples_split=5, random_state=42)
    elif model_type == 'rf':
        model = RandomForestRegressor(n_estimators=50, random_state=42)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
        
    score = compute_model_score(model, X, y)
    print(f"Model {model_type} achieved cross-validation score: {score}")
    return score  # Pushed to Airflow XCom automatically


# Task 5: Pulls scores, selects winner, retrains on all data, saves model
def select_and_save_best_model(**kwargs):
    ti = kwargs['ti']
    
    # Retrieve evaluation results from parallel workers via XCom
    score_lr = ti.xcom_pull(task_ids='train_linear_regression')
    score_dt = ti.xcom_pull(task_ids='train_decision_tree')
    score_rf = ti.xcom_pull(task_ids='train_random_forest')
    
    scores = {
        'lr': score_lr if score_lr is not None else -999999.0,
        'dt': score_dt if score_dt is not None else -999999.0,
        'rf': score_rf if score_rf is not None else -999999.0
    }
    
    # Best Practice: Highest negative MSE (closest to 0) wins!
    best_model_type = max(scores, key=scores.get)
    print(f"Comparing cross-validation scores: {scores}. Selected winner: {best_model_type}")
    
    if scores[best_model_type] == -999999.0:
        print("Insufficient historical records found across all models. Deferring model preservation.")
        return

    X, y = prepare_data('/app/clean_data/fulldata.csv')
    
    if best_model_type == 'lr':
        best_model = LinearRegression()
    elif best_model_type == 'dt':
        model = DecisionTreeRegressor(max_depth=3, min_samples_leaf=3, random_state=42)
    else:
        model = RandomForestRegressor(n_estimators=30, max_depth=3, min_samples_leaf=3, max_features='sqrt', random_state=42)
        
    # Retrain on full historical scope
    best_model.fit(X, y)
    
    output_path = '/app/clean_data/best_model.pickle'
    dump(best_model, output_path)
    print(f"Successfully serialized and saved the best model ({best_model_type}) to {output_path}")


# ==========================================
# DAG DEFINITION
# ==========================================
with DAG(
    dag_id='weather_step3_ml_training',
    tags=['tutorial', 'datascientest'],
    default_args={
        'owner': 'airflow',
        'depends_on_past': False,
        'start_date': datetime(2026, 1, 1),
        'retries': 1,
        'retry_delay': timedelta(seconds=30),
    },
    schedule=[CLEAN_FULL_DATA],  # Listens for the fulldata.csv dataset notification
    catchup=False
) as dag:

    # Task 4': Linear Regression
    task_train_lr = PythonOperator(
        task_id='train_linear_regression',
        python_callable=train_and_score_worker,
        op_kwargs={'model_type': 'lr'}
    )

    # Task 4'': Decision Tree
    task_train_dt = PythonOperator(
        task_id='train_decision_tree',
        python_callable=train_and_score_worker,
        op_kwargs={'model_type': 'dt'}
    )

    # Task 4''': Random Forest
    task_train_rf = PythonOperator(
        task_id='train_random_forest',
        python_callable=train_and_score_worker,
        op_kwargs={'model_type': 'rf'}
    )

    # Task 5: Model Selection
    task_select_best = PythonOperator(
        task_id='select_best_model',
        python_callable=select_and_save_best_model
    )

    # Pipeline structural flow (Parallel training into selection)
    [task_train_lr, task_train_dt, task_train_rf] >> task_select_best