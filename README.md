# 🏡 House Price Prediction Using Machine Learning

## 📌 Project Overview

This project focuses on developing a Machine Learning model capable of predicting house prices based on various property characteristics and geographical factors.

Using a housing dataset, I explored the relationships between different housing attributes and their corresponding median house values, performed exploratory data analysis (EDA), prepared the data for machine learning, and trained multiple regression models to identify the best-performing model.

The project applies supervised machine learning techniques, specifically regression algorithms, to estimate house prices from input features such as median income, geographical location, housing age, population, total rooms, and ocean proximity.

The final model was saved using Joblib, and a reusable prediction function was developed and tested successfully to generate house price estimates from new input data.

### 🎯 Project Objectives

The primary objectives of this project were to:

- Understand the structure and characteristics of a real-world housing dataset.
- Perform exploratory data analysis to identify patterns, distributions, and relationships among variables.
- Identify and handle missing values and potential outliers.
- Prepare numerical and categorical features for machine learning.
- Build and compare multiple regression models.
- Evaluate model performance using appropriate regression metrics.
- Save the best-performing model for future use.
- Develop a reusable function for predicting house prices using new property information.

---

## 📂 Dataset Description

The dataset contains information about different housing properties, including geographical, demographic, and property-related attributes.

### Dataset Features

| Feature | Description |
|---|---|
| `longitude` | Geographic longitude of the property. |
| `latitude` | Geographic latitude of the property. |
| `housing_median_age` | Median age of houses within the area. |
| `total_rooms` | Total number of rooms in the housing block. |
| `total_bedrooms` | Total number of bedrooms in the housing block. |
| `population` | Population of the area. |
| `households` | Number of households in the area. |
| `median_income` | Median income of households in the area. |
| `ocean_proximity` | Categorical variable describing the property's proximity to the ocean. |
| `median_house_value` | Median house value; this is the target variable. |

### Target Variable

The target variable for this project is:

`median_house_value`

This is a regression problem because the objective is to predict a continuous numerical value representing house prices.

---

## 🔎 1. Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand the dataset before building the machine learning models.

The analysis focused on understanding the distribution of variables, identifying unusual observations, examining relationships between features, and discovering patterns that could influence house prices.

### EDA Activities

**1. Dataset Inspection**

- Examined the dataset structure and dimensions.
- Reviewed column names and data types.
- Checked for duplicate records.
- Identified missing values.
- Examined descriptive statistics using statistical summaries.

**2. Univariate Analysis**

Histograms and distribution plots were used to understand the distribution of numerical variables.

This helped identify:
- Skewed distributions.
- Concentrations of observations.
- Potential extreme values.
- Differences in the distribution of housing characteristics.

**3. Bivariate Analysis**

Different visualizations were used to investigate relationships between individual features and house prices.

Some of the relationships explored included:

- Median income versus median house value.
- Housing median age versus median house value.
- Ocean proximity versus median house value.

These visualizations helped reveal how socioeconomic, geographical, and property-related factors relate to housing prices.

**4. Correlation Analysis**

A correlation heatmap was created to examine relationships between numerical variables.

This provided an overview of how numerical features relate to one another and to the target variable.

**5. Geographical Analysis**

Geographical visualizations using longitude and latitude were explored to understand how housing prices vary across different locations.

### Key EDA Observations

- Median income showed an important relationship with median house value.
- Geographical location appeared relevant to housing price differences.
- Ocean proximity showed differences in house values across categories.
- Several numerical variables had different distributions and scales, making preprocessing necessary before model development.

---

## ⚙️ 2. Data Preprocessing and Preparation

After completing the exploratory analysis, the dataset was prepared for machine learning.

The preprocessing stage was important because machine learning algorithms require properly formatted and consistent input data.

### A. Feature and Target Separation

The dataset was divided into:

- **Features (X):** All independent variables used to predict house prices.
- **Target (y):** `median_house_value`.

The target variable was removed from the input features to prevent data leakage.

### B. Handling Missing Values

Missing values were handled using Scikit-learn's `SimpleImputer`.

- Numerical features: Missing values were replaced using the median.
- Categorical features: Missing values were replaced using the most frequent category.

Median imputation was selected for numerical variables because it is less sensitive to extreme values than mean imputation.

### C. Outlier Handling

An IQR-based outlier handling technique was implemented using a custom Scikit-learn transformer.

The Interquartile Range (IQR) was used to determine lower and upper boundaries for numerical features.

Values outside these boundaries were clipped rather than deleted.

This helped reduce the influence of extreme observations while retaining the records in the dataset.

### D. Numerical Feature Scaling

`StandardScaler` was applied to numerical features to standardize their scales.

This was particularly useful for the Linear Regression model.

### E. Categorical Feature Encoding

The `ocean_proximity` feature contained categorical values.

`OneHotEncoder` was used to convert these categories into numerical representations that could be processed by machine learning algorithms.

The parameter `handle_unknown='ignore'` was included to prevent errors when the model encounters previously unseen categories.

### F. Train-Test Split

The dataset was divided into training and testing sets using Scikit-learn's `train_test_split`.

| Dataset | Percentage |
|---|---:|
| Training set | 80% |
| Testing set | 20% |

A `random_state=42` was used to ensure reproducibility.

### G. Preprocessing Pipeline

A Scikit-learn preprocessing pipeline was created to organize the different preprocessing operations.

The numerical pipeline included:

1. Median imputation.
2. IQR-based outlier handling.
3. Standard scaling.

The categorical pipeline included:

1. Most-frequent imputation.
2. One-hot encoding.

A `ColumnTransformer` was then used to apply the appropriate transformations to the numerical and categorical features.

Using pipelines ensured that preprocessing was fitted on the training data and consistently applied to the testing data.

---

## 🤖 3. Model Development

After preparing the dataset, three regression algorithms were implemented and evaluated.

The objective was to compare their predictive performance and identify the most suitable model for the housing price prediction task.

### Models Implemented

**1. Linear Regression**

Linear Regression was used as the baseline model.

It attempts to establish a linear relationship between the independent variables and the target variable.

It provided a reference point against which the performance of more complex models could be compared.

**2. Random Forest Regressor**

Random Forest is an ensemble learning algorithm that combines predictions from multiple decision trees.

It can capture complex relationships and non-linear patterns within datasets.

It was implemented to determine whether an ensemble-based approach could improve prediction performance.

**3. Gradient Boosting Regressor**

Gradient Boosting is another ensemble learning algorithm that builds decision trees sequentially.

Each subsequent tree attempts to correct errors made by previous trees.

It was included to evaluate another tree-based approach to regression.

### Model Training

Each algorithm was incorporated into a Scikit-learn pipeline containing the preprocessing steps.

The models were trained using the training dataset and evaluated using the same testing dataset.

---

## 📊 4. Model Evaluation

After training, the models were evaluated using three regression performance metrics.

### Evaluation Metrics

**Mean Absolute Error (MAE)**

MAE measures the average absolute difference between actual and predicted values.

A lower MAE indicates that predictions are closer to the actual values on average.

**Root Mean Squared Error (RMSE)**

RMSE measures the square root of the average squared prediction errors.

It penalizes larger prediction errors more heavily than MAE.

A lower RMSE indicates better predictive performance.

**R² Score (Coefficient of Determination)**

R² measures how much of the variation in the target variable is explained by the model.

A higher R² generally indicates better predictive performance.

### Model Performance Comparison

The following results were obtained during model evaluation:

| Model | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| Random Forest Regressor | 31,703.28 | 48,995.28 | 0.8168 |
| Gradient Boosting Regressor | 40,394.02 | 58,638.67 | 0.7376 |
| Linear Regression | 51,372.07 | 70,003.95 | 0.6260 |

### Model Evaluation Insights

Based on the evaluation results:

- Random Forest achieved the lowest MAE.
- Random Forest also recorded the lowest RMSE.
- Random Forest achieved the highest R² score of approximately 0.8168.
- Gradient Boosting performed better than Linear Regression across all three evaluation metrics.
- Linear Regression provided a useful baseline but did not perform as well as the tree-based models.

### Best Performing Model

The **Random Forest Regressor** was selected as the best-performing model based on its evaluation results.

Its R² score of approximately 0.8168 indicates that it explained about 81.68% of the variation in house values in the test dataset.

Its MAE of approximately $31,703 indicates an average absolute prediction error of around $31,703 in the dataset's target-value units.

---

## 💾 5. Model Serialization and Saving

After identifying Random Forest as the best-performing model, the trained pipeline was saved using Joblib.

Joblib allows trained machine learning models to be stored and loaded later without having to retrain them from scratch.

The model was saved using:

```python
import joblib

joblib.dump(best_model, 'house_price_model.pkl')
```

To load the saved model:

```python
loaded_model = joblib.load('house_price_model.pkl')
```

Saving the complete pipeline ensures that the fitted preprocessing transformations are retained alongside the trained model.

This makes it possible to pass new property information directly into the model for prediction.

---

## 🏠 6. Building a House Price Prediction Function

To make the model reusable, a custom prediction function was developed.

The function accepts the required property information, organizes the values into a Pandas DataFrame, and passes the input into the saved model to generate a house price estimate.

The function accepts the following inputs:

- Longitude
- Latitude
- Housing median age
- Total rooms
- Total bedrooms
- Population
- Households
- Median income
- Ocean proximity

### Prediction Function

The prediction function was structured to accept new property details and return the estimated house price.

Example structure:

```python
def predict_house_price(
    longitude,
    latitude,
    housing_median_age,
    total_rooms,
    total_bedrooms,
    population,
    households,
    median_income,
    ocean_proximity
):
    input_data = pd.DataFrame([{
        'longitude': longitude,
        'latitude': latitude,
        'housing_median_age': housing_median_age,
        'total_rooms': total_rooms,
        'total_bedrooms': total_bedrooms,
        'population': population,
        'households': households,
        'median_income': median_income,
        'ocean_proximity': ocean_proximity
    }])

    prediction = loaded_model.predict(input_data)

    return prediction[0]
```

*Note: The code above illustrates the function structure. The actual function used in the project should be retained if its implementation differs.*

### Testing the Prediction Function

After creating the function, it was tested with a set of property details to confirm that the saved model could generate predictions successfully.

**Example prediction result:**

```text
Estimated House Price: $463,815.19
```

The function successfully returned an estimated house price of **$463,815.19** for the supplied input values.

This demonstrated that the saved model could accept new property information and produce predictions without repeating the model training process.

*The predicted value is a model estimate based on the dataset and supplied inputs, not a verified market valuation.*

---

## 🛠️ 7. Technologies and Libraries Used

The project was developed using Python and the following libraries:

| Tool / Library | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Data preprocessing, model development, and evaluation |
| Joblib | Model serialization and loading |
| Jupyter Notebook | Project development and experimentation |

---

## 📁 8. Project Structure

The repository can be organized as follows:

```text
House-Price-Prediction/
│
├── data/
│   └── housing.csv
│
├── notebooks/
│   └── house_price_prediction.ipynb
│
├── models/
│   └── house_price_model.pkl
│
├── visualizations/
│   ├── house_price_distribution.png
│   ├── correlation_heatmap.png
│   ├── income_vs_house_price.png
│   └── geographical_distribution.png
│
├── README.md
│
└── requirements.txt
```

*The structure is a suggested organization for the repository. Include only files and folders that are actually present in your GitHub project.*

---

## 📦 9. Installation and Usage

To run this project locally:

### Step 1: Clone the Repository

```bash
git clone https://github.com/yourusername/House-Price-Prediction.git
```

### Step 2: Navigate into the Project Directory

```bash
cd House-Price-Prediction
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Open the Jupyter Notebook

```bash
jupyter notebook
```

Open the notebook inside the `notebooks` directory to explore the complete analysis and model development process.

### Step 5: Load the Saved Model

```python
import joblib

model = joblib.load('models/house_price_model.pkl')
```

You can then use the loaded model to make predictions with new property information.

---

## 📈 10. Project Conclusion

This project provided practical experience in developing an end-to-end supervised machine learning solution for a regression problem.

The workflow covered the major stages of a machine learning project, beginning with data inspection and exploratory data analysis, followed by data cleaning, preprocessing, model development, and evaluation.

Three regression algorithms were implemented and compared: Linear Regression, Random Forest Regressor, and Gradient Boosting Regressor.

Based on the evaluation results, Random Forest emerged as the best-performing model, achieving an R² score of approximately 81.68%, an MAE of $31,703.28, and an RMSE of $48,995.28.

The final model was saved using Joblib, and a reusable prediction function was developed and tested successfully, producing an estimated house price of $463,815.19 for the sample property input.

Overall, this project strengthened my understanding of the machine learning workflow, regression modelling, data preprocessing, model evaluation, and model deployment fundamentals.

It also reinforced the importance of translating raw data into meaningful insights and building machine learning solutions that can generate predictions from new data.

---

## 🚀 Skills Demonstrated

Through this project, I demonstrated practical experience in:

- Exploratory Data Analysis (EDA).
- Data cleaning and preprocessing.
- Handling missing values.
- Outlier detection and treatment.
- Numerical feature scaling.
- Categorical feature encoding.
- Data visualization.
- Regression modelling.
- Linear Regression.
- Random Forest Regression.
- Gradient Boosting Regression.
- Model evaluation using MAE, RMSE, and R².
- Scikit-learn pipelines.
- Model serialization using Joblib.
- Building reusable prediction functions.

---

**Project Status:** Completed ✅

**Author:** Emmanuel Adeyemi

**Field:** Data Science / Machine Learning
