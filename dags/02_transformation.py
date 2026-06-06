import os
import json
import pandas as pd
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.datasets import Dataset

# Define the Datasets for data-driven scheduling
RAW_WEATHER_DATA = Dataset('file://app/raw_files/')
CLEAN_FULL_DATA = Dataset('file://app/clean_data/fulldata.csv')

def transform_data_into_csv(n_files=None, filename='data.csv'):
    parent_folder = '/app/raw_files'
    if not os.path.exists(parent_folder):
        print(f"Directory {parent_folder} does not exist yet.")
        return
        
    # List and sort all json files in reverse chronological order
    files = sorted([f for f in os.listdir(parent_folder) if f.endswith('.json')], reverse=True)
    if n_files:
        files = files[:n_files]

    dfs = []
    for f in files:
        with open(os.path.join(parent_folder, f), 'r') as file:
            try:
                data_temp = json.load(file)
                if not data_temp:
                    continue
            except json.JSONDecodeError:
                continue
                
        for data_city in data_temp:
            if 'main' in data_city and 'temp' in data_city['main']:
                dfs.append({
                    # HIER DIE FORMEL ANWENDEN:
                    'temperature': round(data_city['main']['temp'] - 273.15, 2),
                    'city': data_city['name'],
                    'pression': data_city['main']['pressure'],
                    'date': f.split('.json')[0]
                })

    if dfs:
        df = pd.DataFrame(dfs)
        output_dir = '/app/clean_data'
        os.makedirs(output_dir, exist_ok=True)
        df.to_csv(os.path.join(output_dir, filename), index=False)
        print(f"{filename} successfully updated with {len(df)} rows.")
    else:
        print(f"No valid data found to write into {filename}.")

with DAG(
    dag_id='weather_step2_transformation',
    tags=['tutorial', 'datascientest'],
    default_args={
        'owner': 'airflow',
        'depends_on_past': False,
        'start_date': datetime(2026, 1, 1),
        'retries': 1,
        'retry_delay': timedelta(seconds=30),
    },
    schedule=[RAW_WEATHER_DATA],  # Triggered automatically when step1 finishes
    catchup=False
) as dag:

    task_transform_latest = PythonOperator(
        task_id='transform_latest_20',
        python_callable=transform_data_into_csv,
        op_kwargs={'n_files': 20, 'filename': 'data.csv'}
    )

    task_transform_all = PythonOperator(
        task_id='transform_all_files',
        python_callable=transform_data_into_csv,
        op_kwargs={'n_files': None, 'filename': 'fulldata.csv'},
        outlets=[CLEAN_FULL_DATA]  # Triggers the upcoming ML DAG
    )

    [task_transform_latest, task_transform_all]