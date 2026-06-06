import os
import json
import requests
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.models import Variable
from airflow.datasets import Dataset  



# Define the Dataset that this DAG will update
RAW_WEATHER_DATA = Dataset('file://app/raw_files/')

def fetch_weather_data(**kwargs):
    cities = Variable.get("cities", deserialize_json=True, default_var=['paris', 'london', 'washington'])
    api_key = os.environ.get("OPENWEATHER_API_KEY")
    

    
    logical_date_str = kwargs['logical_date'].strftime('%Y-%m-%d %H:%M')
    filename = f"/app/raw_files/{logical_date_str}.json"
    
    all_city_data = []
    for city in cities:
        url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={api_key}"
        try:
            response = requests.get(url, timeout=10)
            if response.status_code == 200:
                all_city_data.append(response.json())
            else:
                print(f"Error for city {city}: Status code {response.status_code}")
        except Exception as e:
            print(f"HTTP request failed for {city}: {str(e)}")
            
    if all_city_data:
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        with open(filename, 'w') as f:
            json.dump(all_city_data, f)
        print(f"Successfully saved API data to {filename}")
    else:
        raise Exception("No weather data could be retrieved from the API.")

with DAG(
    dag_id='weather_step1_retrieve',
    tags=['tutorial', 'datascientest'],
    default_args={
        'owner': 'airflow',
        'depends_on_past': False,
        'start_date': datetime(2026, 1, 1),
        'retries': 1,
        'retry_delay': timedelta(seconds=30),
    },
    schedule_interval='*/1 * * * *',  # Runs every minute
    catchup=False
) as dag:

    # By defining outlets, Airflow notifies the system upon task success
    task_fetch_data = PythonOperator(
        task_id='fetch_weather_data',
        python_callable=fetch_weather_data,
        outlets=[RAW_WEATHER_DATA]  # Triggers dependent DAGs when finished successfully
    )
