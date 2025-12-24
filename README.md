# 📦 ECPS - Efficient Container Placement System

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit_Learn-ML-orange?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data-green?style=for-the-badge&logo=pandas&logoColor=white)

**An ML-powered container yard optimization system that predicts container departure times and assigns optimal storage locations to minimize retrieval operations.**

[Demo Video](#-demo) • [Features](#-features) • [How It Works](#-how-it-works) • [Results](#-output)

</div>

---

## 📋 Project Overview

The **Efficient Container Placement System (ECPS)** addresses a critical challenge in port terminal operations: optimizing container placement to reduce the number of reshuffling operations during retrieval.

### 🎯 The Problem

In container yards, containers are stacked in multiple levels. When a container at the bottom needs to be retrieved, all containers above it must be moved first. This creates:
- ⏱️ Increased retrieval time
- 💰 Higher operational costs
- 🚛 Traffic congestion in the yard

### 💡 The Solution

ECPS uses **Machine Learning** to:
1. **Predict** when each container will be collected
2. **Place** containers likely to leave soonest on **TOP** (Level 3)
3. **Separate** 20-foot and 40-foot containers into different zones

---

## 🎬 Demo

📹 **Video Walkthrough**: [ECPS_DEMO.mp4](./ECPS_DEMO.mp4)

The demo showcases:
- Training the ML model on historical data
- Predicting departure times for new containers
- Automatic location assignment optimization
- Output CSV with optimized placements

---

## 🛠️ Technology Stack

| Technology       | Purpose                              |
| ---------------- | ------------------------------------ |
| **Python 3.10+** | Core programming language            |
| **Pandas**       | Data manipulation & analysis         |
| **Scikit-Learn** | Machine Learning (Linear Regression) |
| **NumPy**        | Numerical operations                 |

---

## ✨ Features

### 🤖 Machine Learning Model
- **Algorithm**: Linear Regression for time-series prediction
- **Training Data**: Historical container arrival/departure patterns
- **Features**: Entry time, container size, status (Export/Local)

### 📊 Smart Placement Logic
- ✅ **Top-down filling**: Containers leaving soonest placed on Level 3 (top)
- ✅ **Size segregation**: 20ft and 40ft containers in separate blocks
- ✅ **No mixed stacking**: Prevents operational complications

### 📍 Location Format
```
B{Block}{Row}{Bay}{Level}
Example: B1A31 = Block 1, Row A, Bay 3, Level 1
```

---

## 🔄 How It Works

### Algorithm Flow

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│  Historical     │────▶│   Train ML      │────▶│   Predict       │
│  Data (CSV)     │     │   Model         │     │   Departure     │
└─────────────────┘     └─────────────────┘     └─────────────────┘
                                                        │
                                                        ▼
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│  Output CSV     │◀────│   Assign        │◀────│   Sort by       │
│  with Locations │     │   Locations     │     │   Leave Time    │
└─────────────────┘     └─────────────────┘     └─────────────────┘
```

### Placement Strategy

| Priority | Container        | Placement        |
| -------- | ---------------- | ---------------- |
| 1st      | Leaving soonest  | Level 3 (Top)    |
| 2nd      | Leaving mid-term | Level 2 (Middle) |
| 3rd      | Leaving latest   | Level 1 (Bottom) |

This ensures containers on top are always the ones that need to leave first, **eliminating unnecessary reshuffling**.

---

## 🚀 Installation & Setup

### Prerequisites
- Python 3.10 or higher

### 1. Install Dependencies
```bash
pip install pandas scikit-learn numpy
```

### 2. Prepare Data Files

**past_data.csv** (Training Data):
```csv
REF_ID,CON_NUM,IN_TIME,OUT_TIME,CON_SIZE,STATUS,VALIDITY
1,CONT001,24/12/2024 08:00,25/12/2024 14:00,20,E,1
2,CONT002,24/12/2024 09:00,26/12/2024 10:00,40,L,1
...
```

**indata.csv** (Containers to Place):
```csv
ID,IN_TIME,CON_SIZE,STATUS
1,24/12/2024 10:00,20,E
2,24/12/2024 10:30,40,L
...
```

### 3. Run the Model
```bash
python "TRAINED MODEL.py"
```

---

## 📤 Output

### Console Output
```
MAE:  86400.0
MSE:  7464960000.0
R2   0.85

--- Container Count ---
20-foot containers: 45
40-foot containers: 32

20-foot containers: Block 1 to Block 2
40-foot containers: Starting from Block 10

--- Sample Output ---
   CON_SIZE  IN_TIME_NUMERIC STATUS  OUT_TIME_PREDICTED LOCATION
1        20     1735028400.0      E        1735114800.0    B1A93
2        20     1735030200.0      E        1735116600.0    B1A92
...

✓ Containers leaving soonest are now on TOP (Level 3)
✓ 20-foot and 40-foot containers are in separate blocks
```

### Output File: `with pos.csv`
Contains all containers with their assigned optimal locations.

---

## 📁 Project Structure

```
ECPS/
├── TRAINED MODEL.py     # Main ML training & prediction script
├── past_data.csv        # Historical data for training
├── indata.csv           # New containers to assign locations
├── with pos.csv         # Output with assigned locations
├── README.md            # Documentation
├── video_script.md      # Demo walkthrough script
└── ECPS_DEMO.mp4        # Demo video
```

---

## 📊 Model Performance

| Metric  | Value       | Description                  |
| ------- | ----------- | ---------------------------- |
| **MAE** | ~86,400 sec | Mean Absolute Error (~1 day) |
| **R²**  | 0.85        | 85% variance explained       |

The model achieves good accuracy for predicting container departure times based on entry patterns.

---

## 🔑 Key Benefits

| Benefit                | Impact                                   |
| ---------------------- | ---------------------------------------- |
| 🚀 **Faster Retrieval** | Reduced reshuffling operations           |
| 💰 **Cost Savings**     | Lower crane/labor usage                  |
| 📈 **Throughput**       | More containers processed per day        |
| 🎯 **Accuracy**         | ML-based predictions vs. manual guessing |

---

## ⚙️ Configuration

### Yard Layout (Configurable in code)
- **Blocks**: Starting from 1 (20ft) and 10 (40ft)
- **Rows**: A, B, C per block
- **Bays**: 1-9 per row
- **Levels**: 1 (bottom) to 3 (top)

---

## 📜 License

This project is built for educational and demonstration purposes.

---

<div align="center">

**Author**: Jayra  
**Date**: December 2024

</div>
