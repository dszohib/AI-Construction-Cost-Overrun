# AI Construction Cost Overrun Predictor

Machine Learning system to predict:

- Construction Cost Overrun (Regression)
- Project Delay Risk (Classification)

## Python Version
Compatible with Python 3.14.1

## Installation

python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

## Run Steps

1. Generate Dataset
python generate_dataset.py

2. Train Models
python train_model.py

3. Predict
python predict.py

## Output

data/construction_dataset.csv
models/cost_overrun_model.pkl
models/delay_risk_model.pkl
models/scaler.pkl

## Author
Zohib Khan# AI-Construction-Cost-Overrun
