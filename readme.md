# Weather Data & Machine Learning Pipeline

## Architecture Overview
the process was splited into 3 parts:

1. **weather_step1_retrieve**: Runs every minute (`*/1 * * * *`) via cron. Fetches live data for 5 cities from the OpenWeatherMap API and saves raw JSON files to `/app/raw_files/`. The target cities are predefined in the Airflow UI and read directly from Airflow Variables.

2. **weather_step2_transformation**: Automatically triggered by the arrival of new raw files. Processes JSON data into `data.csv` (last 20 records for the live dashboard) and `fulldata.csv` (complete historical records for ML).

3. **weather_step3_ml_training**: Automatically triggered as soon as `fulldata.csv` is updated. Prepares data, trains 3 models in parallel (Linear Regression, Decision Tree, Random Forest), evaluates them via Cross-Validation, and saves the best performing model using XCom.

## Services
- **Airflow Webserver Port:** 8085
- **Flower (Celery Monitoring) Port:** 5555
- **Live Dash Dashboard Port:** 8050