## Weather Prediction Model — Machine Learning

This project focuses on predicting next-day temperature using historical weather data.  
Multiple machine learning models were trained and evaluated, with performance measured using **RMSE (Root Mean Squared Error)**.

---

## Project Overview

Accurate weather prediction is essential for many real-world applications such as agriculture, transportation, and energy planning.  
In this project, I built and compared different regression-based machine learning models to predict next-day temperature using historical weather features.

---

## Models Used

- Baseline Model (Mean prediction)
- Linear Regression
- Random Forest Regressor

The baseline model serves as a reference point, while advanced models demonstrate performance improvements over naive predictions.

---

## Dataset

- The dataset represents multi-year daily weather data
- Features include:
  - Temperature
  - Humidity
  - Wind Speed
  - Atmospheric Pressure
- The dataset is programmatically generated to simulate realistic weather conditions
- A CSV file (`weather_data.csv`) is automatically created when the script is executed

---

## Feature Engineering

The target variable (`next_day_temperature`) is generated using a combination of:
- Previous day temperature
- Humidity
- Wind speed
- Random noise to simulate real-world uncertainty

This approach allows controlled experimentation and reproducibility.

---

## Model Evaluation

Performance is evaluated using RMSE (Root Mean Squared Error).

### Results:

| Model              | RMSE |
|-------------------|------|
| Baseline           | 6.56 |
| Linear Regression  | 1.93 |
| Random Forest      | 2.06 |

RMSE was reduced by approximately 69% compared to the baseline model

---

## Key Insights

- Linear Regression slightly outperformed Random Forest due to the mostly linear structure of the data
- Random Forest introduced additional complexity, which did not significantly improve performance for this dataset
- Model comparison highlights the importance of choosing the right model for the data characteristics

---

## Technologies Used

- Python
- NumPy
- Pandas
- scikit-learn

---

## How to Run

1. Clone the repository
2. Navigate to the project directory
3. Run the script:

```bash
python main.py

The script will automatically generate the dataset, train the models, and display evaluation results.

---

## Conclusion

This project demonstrates a complete machine learning workflow:

Data generation

Feature engineering

Model training

Performance evaluation

Model comparison

It highlights how different regression models behave under the same data conditions and emphasizes the importance of baseline evaluation.

---

## Author

Hacı Osman Budak