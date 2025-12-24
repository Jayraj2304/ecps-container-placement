import pandas as pd
from datetime import datetime
from sklearn import metrics
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# 1. robust datetime conversion
def convert_to_datetime(timestamp_str):
    date_formats = ['%d/%m/%Y %H:%M', '%d-%m-%y %H:%M:%S', '%Y-%m-%d %H:%M:%S']
    for date_format in date_formats:
        try:
            return datetime.strptime(str(timestamp_str), date_format)
        except ValueError:
            pass
    return None

# 2. Use timestamp for accurate numerical representation
def calculate_numerical_value(dt_obj):
    if pd.isnull(dt_obj):
        return None
    return dt_obj.timestamp()

# --- LOAD AND TRAIN ---
df = pd.read_csv('past_data.csv')

# Fix: Apply dropna inplace
df.dropna(inplace=True)

df['IN_TIME'] = df['IN_TIME'].apply(convert_to_datetime)
df['OUT_TIME'] = df['OUT_TIME'].apply(convert_to_datetime)


df.drop(["REF_ID", "CON_NUM", "VALIDITY"], axis=1, inplace=True)
df = pd.get_dummies(data=df, drop_first=True)

df['IN_TIME_NUMERIC'] = df['IN_TIME'].apply(calculate_numerical_value)
df['OUT_TIME_NUMERIC'] = df['OUT_TIME'].apply(calculate_numerical_value)

df.dropna(inplace=True)

# Select Features and Target
# We define the list of feature columns exactly as used in training
feature_cols = ["IN_TIME_NUMERIC", "CON_SIZE", "STATUS_L"]

# Ensure STATUS_L exists (if data only had 'E', get_dummies might drop it if E is first, or keep it if L is first. 
# We need to handle cases where columns might be missing roughly, but for now we follow your logic)
# If 'STATUS_L' is crucial, we must ensure it exists. 
# With drop_first=True on {E, L}, if E is dropped, we get STATUS_L.
if 'STATUS_L' not in df.columns:
    # If the dummy variable wasn't created (e.g. only one value in column), create it
    df['STATUS_L'] = 0 

X = df[feature_cols]
y = df["OUT_TIME_NUMERIC"]

x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=2)

lr = LinearRegression()
lr.fit(x_train, y_train)
y_pred = lr.predict(x_test)

print('MAE: ', metrics.mean_absolute_error(y_test, y_pred))
print('MSE: ', metrics.mean_squared_error(y_test, y_pred))
print('R2', metrics.r2_score(y_test, y_pred))


# --- PREDICTION ---
ind = pd.read_csv('indata.csv')
ind.dropna(inplace=True) # Fix: inplace

# Keep reference to ID for final output if needed, but we can just use index
ind_ids = ind['ID']

ind['IN_TIME'] = ind['IN_TIME'].apply(convert_to_datetime)
ind['IN_TIME_NUMERIC'] = ind['IN_TIME'].apply(calculate_numerical_value)

# One-hot encoding for prediction data
ind_encoded = pd.get_dummies(data=ind, drop_first=True)

# Align columns: Ensure the prediction Dataframe has exactly the same columns as the Training Dataframe
for col in feature_cols:
    if col not in ind_encoded.columns:
        ind_encoded[col] = 0 # Add missing columns with 0

# Select only the columns we trained on, in the correct order
X_pred = ind_encoded[feature_cols]

ind['OUT_TIME_PREDICTED'] = lr.predict(X_pred)

# Sort by predicted leave time (ascending = soonest first)
ind.sort_values(by='OUT_TIME_PREDICTED', ascending=True, inplace=True)

# --- ASSIGN LOCATIONS ---
# CORRECTED LOGIC:
# 1. Separate containers by size (20ft vs 40ft) - no mixed stacking allowed
# 2. Fill levels from TOP (3) to BOTTOM (1) so containers leaving soonest are on top
# 3. Containers leaving soonest get Level 3 (top), then 2, then 1 (bottom)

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
    return current_block  # Return last block used for next size group

# Separate containers by size
containers_20 = ind[ind['CON_SIZE'] == 20].copy()
containers_40 = ind[ind['CON_SIZE'] == 40].copy()

print(f"\n--- Container Count ---")
print(f"20-foot containers: {len(containers_20)}")
print(f"40-foot containers: {len(containers_40)}")

# Assign locations to 20-foot containers (starting from Block 1)
if len(containers_20) > 0:
    last_block_20 = assign_locations_by_size(containers_20, start_block=1)
    print(f"20-foot containers: Block 1 to Block {last_block_20}")
else:
    last_block_20 = 0

# Assign locations to 40-foot containers (starting from a new block after 20-foot)
# We use a separate block range to ensure no mixing
if len(containers_40) > 0:
    # Start 40-foot containers from Block 10 to clearly separate zones
    assign_locations_by_size(containers_40, start_block=10)
    print(f"40-foot containers: Starting from Block 10")

# Combine back together
ind_final = pd.concat([containers_20, containers_40])

# Reset index and name it ID for the final CSV
ind_final.reset_index(drop=True, inplace=True)
ind_final.index += 1
ind_final.index.name = 'ID'

print("\n--- Sample Output ---")
print(ind_final[['CON_SIZE', 'IN_TIME_NUMERIC', 'STATUS', 'OUT_TIME_PREDICTED', 'LOCATION']].head(20))
ind_final.to_csv("with pos.csv")

print("\n✓ Containers leaving soonest are now on TOP (Level 3)")
print("✓ 20-foot and 40-foot containers are in separate blocks (no mixed stacking)")
