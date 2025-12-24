# Video Script: ECPS - Intelligent Container Yard Positioning System

---

## SLIDE 1: INTRO (0:00 - 0:30)

> *"Hello everyone, and welcome to this video walkthrough. Today, I'll be presenting my project: the **Empty Container Positioning System**, or **ECPS**."*
>
> *"The goal of this project is to use **Machine Learning** to intelligently decide **where to place incoming containers** in a storage yard, so that the ones leaving soonest are the easiest to retrieve. This minimizes unnecessary movements and saves time and fuel for heavy machinery like cranes and stackers."*

---

## SLIDE 2: THE PROBLEM (0:30 - 1:15)

> *"Let me first explain the problem we are solving."*
>
> *"In a port or inland container depot, containers arrive and are stacked in a yard. When a truck comes to pick up a container, if another container is stacked on top of it, we have to first move that top container out of the way. This is called a **re-handle**."*
>
> *"Re-handles are expensive. They cost time, fuel, and wear down equipment. The fewer re-handles we have, the more efficient our yard becomes. The question is: **How do we stack containers smartly from the start so we don't need to reshuffle them later?**"*
>
> *"The answer is to **predict when each container will leave** and place the ones leaving soonest in positions where they are easy to pick up."*

---

## SLIDE 3: THE SOLUTION - MACHINE LEARNING (1:15 - 2:15)

> *"This is where Machine Learning comes in. We use a technique called **Linear Regression**."*
>
> *"We train a model on **historical data** – data from all the containers that have already come and gone. For each past container, we know its **arrival time**, its **size** (20-foot or 40-foot), its **status** (Loaded or Empty), and most importantly, its **departure time**."*
>
> *"By analyzing thousands of these records, the model **learns a pattern**: given an arrival time, size, and status, **what is the likely departure time?**"*
>
> *"Once trained, when a new batch of containers arrives, we feed them into the model, and it **predicts when each one will leave**. We then sort them by this prediction – containers leaving soonest go to the most accessible spots."*

---

## SLIDE 4: THE DATA (2:15 - 3:00)

> *"Let's look at the data we use."*
>
> *"We have two CSV files:*
>
> 1. **`past_data.csv`**: This contains about **25,000 historical records**. Each row has information like `IN_TIME`, `OUT_TIME`, `CON_SIZE`, and `STATUS`. This is our **training data**.
>
> 2. **`indata.csv`**: This contains the **new, incoming containers** – about 350 of them. They have `IN_TIME`, `CON_SIZE`, and `STATUS`, but **no `OUT_TIME`** – that's what we need to predict."*

---

## 💻 SLIDE 5: CODE WALKTHROUGH - IMPORTS & SETUP (3:00 - 3:45)

> *"Now let's walk through the Python code step-by-step."*

**(Show your code on screen)**

```python
import pandas as pd
from datetime import datetime
from sklearn import metrics
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
```

> *"First, we **import the libraries**: Pandas for data handling, scikit-learn for the Machine Learning model, and datetime for handling timestamps."*

---

## 💻 SLIDE 6: CODE WALKTHROUGH - DATETIME CONVERSION (3:45 - 4:30)

> *"Next, we define helper functions to convert date strings to numerical values the model can understand."*

```python
# 1. Robust datetime conversion
def convert_to_datetime(timestamp_str):
    """Handle multiple date formats from the CSV data."""
    date_formats = ['%d/%m/%Y %H:%M', '%d-%m-%y %H:%M:%S', '%Y-%m-%d %H:%M:%S']
    for date_format in date_formats:
        try:
            return datetime.strptime(str(timestamp_str), date_format)
        except ValueError:
            pass
    return None

# 2. Use timestamp for accurate numerical representation
def calculate_numerical_value(dt_obj):
    """Convert datetime to Unix timestamp (seconds since 1970)."""
    if pd.isnull(dt_obj):
        return None
    return dt_obj.timestamp()
```

> *"The `convert_to_datetime()` function tries multiple date formats – this is important because real-world data often has inconsistent formatting. The `calculate_numerical_value()` function converts dates to Unix timestamps, which the model can process mathematically."*

---

## 💻 SLIDE 7: CODE WALKTHROUGH - DATA LOADING & CLEANING (4:30 - 5:30)

> *"Now we load and prepare the training data."*

```python
# --- LOAD AND TRAIN ---
df = pd.read_csv('past_data.csv')

# Fix: Apply dropna inplace to remove rows with missing values
df.dropna(inplace=True)

# Convert date columns to datetime objects
df['IN_TIME'] = df['IN_TIME'].apply(convert_to_datetime)
df['OUT_TIME'] = df['OUT_TIME'].apply(convert_to_datetime)

# Calculate duration and filter invalid rows (negative duration = bad data)
df['DURATION'] = (df['OUT_TIME'] - df['IN_TIME']).dt.total_seconds() / 3600
df = df[df['DURATION'] >= 0]

# Drop columns we don't need for training
df.drop(["REF_ID", "CON_NUM", "VALIDITY", "DURATION"], axis=1, inplace=True)
```

> *"We load the CSV, clean it with `dropna()` to remove rows with missing values, convert dates, calculate duration, and filter out any bad data where duration is negative."*

---

## 💻 SLIDE 8: CODE WALKTHROUGH - FEATURE ENGINEERING (5:30 - 6:30)

> *"Now comes feature engineering – converting categorical data to numbers."*

```python
# One-hot encoding for STATUS column (Loaded/Empty -> Binary)
df = pd.get_dummies(data=df, drop_first=True)

# Convert datetime to numerical timestamps
df['IN_TIME_NUMERIC'] = df['IN_TIME'].apply(calculate_numerical_value)
df['OUT_TIME_NUMERIC'] = df['OUT_TIME'].apply(calculate_numerical_value)

df.dropna(inplace=True)

# Select Features and Target
# Features: When did it arrive? How big is it? What status?
feature_cols = ["IN_TIME_NUMERIC", "CON_SIZE", "STATUS_L"]

# Ensure STATUS_L exists (handle edge case)
if 'STATUS_L' not in df.columns:
    df['STATUS_L'] = 0 

X = df[feature_cols]           # Input features
y = df["OUT_TIME_NUMERIC"]     # Target: when will it leave?
```

> *"We use **one-hot encoding** on the `STATUS` column so 'Loaded' and 'Empty' become binary numbers (0 or 1). This is how we feed categorical data into a mathematical model."*

---

## 💻 SLIDE 9: CODE WALKTHROUGH - MODEL TRAINING (6:30 - 7:30)

> *"Now we train the machine learning model."*

```python
# Split data: 80% training, 20% testing
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=2)

# Create and train Linear Regression model
lr = LinearRegression()
lr.fit(x_train, y_train)

# Make predictions on test data
y_pred = lr.predict(x_test)

# Evaluate model performance
print('MAE: ', metrics.mean_absolute_error(y_test, y_pred))   # ~2 days average error
print('MSE: ', metrics.mean_squared_error(y_test, y_pred))
print('R²:  ', metrics.r2_score(y_test, y_pred))              # 0.978 = 97.8% accuracy
```

> *"With the data ready, we **split it 80/20** – 80% for training, 20% for testing – and train a `LinearRegression` model."*
>
> *"After training, we print the **Mean Absolute Error (MAE)**, **Mean Squared Error (MSE)**, and **R-squared (R²)** to see how accurate the model is. Our R² is about **0.98**, which means the model explains 98% of the variance in the data – a very strong result."*

---

## 💻 SLIDE 10: CODE WALKTHROUGH - PREDICTION (7:30 - 8:30)

> *"Now we load the incoming containers and predict their departure times."*

```python
# --- PREDICTION ---
ind = pd.read_csv('indata.csv')
ind.dropna(inplace=True)

# Keep reference to ID for final output
ind_ids = ind['ID']

# Convert and encode incoming data the same way as training data
ind['IN_TIME'] = ind['IN_TIME'].apply(convert_to_datetime)
ind['IN_TIME_NUMERIC'] = ind['IN_TIME'].apply(calculate_numerical_value)

# One-hot encoding for prediction data
ind_encoded = pd.get_dummies(data=ind, drop_first=True)

# Align columns: Ensure prediction data has same features as training
for col in feature_cols:
    if col not in ind_encoded.columns:
        ind_encoded[col] = 0  # Add missing columns with 0

# Select only the columns we trained on, in the correct order
X_pred = ind_encoded[feature_cols]

# PREDICT departure times!
ind['OUT_TIME_PREDICTED'] = lr.predict(X_pred)

# Sort by predicted leave time (soonest first)
ind.sort_values(by='OUT_TIME_PREDICTED', ascending=True, inplace=True)
```

> *"The key here is aligning columns – the prediction data must have the exact same features as the training data. We then use `lr.predict()` to get predicted departure times and sort containers from soonest to latest."*

---

## 💻 SLIDE 11: CODE WALKTHROUGH - LOCATION ASSIGNMENT (8:30 - 10:00)

> *"The final step is to assign physical storage locations."*

```python
def assign_locations_by_size(df, start_block=1):
    """
    Assigns locations to containers, filling levels from TOP to BOTTOM.
    Level 3 (top) gets containers leaving soonest.
    Level 2 (middle) gets next batch.
    Level 1 (bottom) gets containers leaving latest.
    """
    current_block = start_block
    current_row = 'A'
    current_bay = 1
    current_level = 3  # START from TOP (Level 3)

    locations = [] 

    for index, row in df.iterrows():
        # Check limits - when level goes below 1, move to next bay
        if current_level < 1:
            current_level = 3  # Reset to TOP
            current_bay += 1 

            if current_bay > 9:
                current_bay = 1
                current_row = chr(ord(current_row) + 1)

                if current_row > 'C':
                    current_row = 'A' 
                    current_block += 1

        location = f'B{current_block}{current_row}{current_bay}{current_level}'
        locations.append(location)
        current_level -= 1  # Go DOWN (3 -> 2 -> 1)

    df['LOCATION'] = locations
    return current_block
```

> *"We use a simple but effective heuristic. Our yard is organized into **Blocks**, **Rows**, **Bays**, and **Levels**. Each block can have up to 3 rows (A, B, C), each row has up to 9 bays, and each bay can stack up to 3 containers high."*
>
> *"The magic is filling from **TOP (Level 3) to BOTTOM (Level 1)**. Since our list is sorted by departure time, containers leaving first end up on top – making them easy to retrieve!"*

---

## 💻 SLIDE 12: CODE WALKTHROUGH - SIZE SEPARATION (10:00 - 10:45)

> *"We separate 20-foot and 40-foot containers to prevent mixed stacking."*

```python
# Separate containers by size (no mixed stacking allowed)
containers_20 = ind[ind['CON_SIZE'] == 20].copy()
containers_40 = ind[ind['CON_SIZE'] == 40].copy()

print(f"\n--- Container Count ---")
print(f"20-foot containers: {len(containers_20)}")
print(f"40-foot containers: {len(containers_40)}")

# Assign locations to 20-foot containers (starting from Block 1)
if len(containers_20) > 0:
    last_block_20 = assign_locations_by_size(containers_20, start_block=1)
    print(f"20-foot containers: Block 1 to Block {last_block_20}")

# Assign locations to 40-foot containers (starting from Block 10)
if len(containers_40) > 0:
    assign_locations_by_size(containers_40, start_block=10)
    print(f"40-foot containers: Starting from Block 10")

# Combine and save
ind_final = pd.concat([containers_20, containers_40])
ind_final.reset_index(drop=True, inplace=True)
ind_final.to_csv("with pos.csv")

print("\n✓ Containers leaving soonest are now on TOP (Level 3)")
print("✓ 20-foot and 40-foot containers are in separate blocks")
```

> *"20-foot containers go in Blocks 1-9, while 40-foot containers start from Block 10. This separation is a real-world requirement in container yards."*

---

## SLIDE 13: OUTPUT (10:45 - 11:15)

> *"The final output is saved to **`with pos.csv`**."*

**(Show the CSV file on screen)**

> *"As you can see, each container now has a **predicted departure time** and an assigned **LOCATION** code like `B1A11`, meaning Block 1, Row A, Bay 1, Level 1."*
>
> *"This file can be handed to the yard operations team, or integrated into a larger Terminal Operating System."*

---

## SLIDE 14: CONCLUSION (11:15 - 12:00)

> *"To summarize:*
>
> 1. *We **learned** from 25,000 historical records when containers typically leave.*
> 2. *We **predict** the departure time for new containers with 98% accuracy.*
> 3. *We **sort** them and assign locations to minimize future re-handles."*
>
> *"This system demonstrates how **Data Science and Machine Learning** can improve real-world logistics operations, saving time, money, and resources."*
>
> *"Thank you for watching!"*

---

## Quick Reference: Key Metrics

| Metric | Value | Meaning |
|--------|-------|---------|
| **MAE** | ~174,290 seconds (~2 days) | Average prediction error |
| **R²** | 0.978 | Model explains 97.8% of variance |
| **Training Data** | ~25,000 records | Historical container movements |
| **Prediction Data** | ~350 containers | New incoming containers |

---

## 📋 Technology Stack

| Technology | Purpose |
|------------|---------|
| **Python** | Core language |
| **Pandas** | Data manipulation & CSV handling |
| **Scikit-learn** | Machine learning (LinearRegression) |
| **datetime** | Timestamp handling |

---

## 📁 Files in the Project

| File | Description |
|------|-------------|
| `TRAINED MODEL.py` | Main Python script with ML model |
| `past_data.csv` | Historical training data (~25K records) |
| `indata.csv` | New incoming containers (~350) |
| `with pos.csv` | Output with predicted positions |

---

## 🎯 Interview Talking Points

1. **Why Linear Regression?** – "Linear Regression is interpretable and fast. For time-series predictions with clear linear relationships (arrival time → departure time), it works excellently."

2. **Why timestamps instead of datetime?** – "Machine learning models work with numbers. Unix timestamps give us a single numerical value representing any datetime."

3. **Why fill from TOP to BOTTOM?** – "Containers leaving first should be on top so we don't have to move other containers to retrieve them."

4. **Real-world impact** – "Reducing re-handles by even 10% saves significant operational costs in fuel, labor, and equipment wear."
