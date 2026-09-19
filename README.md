# 🧠 Dyslexia Detection & Early Risk Assessment Platform

## Overview
**Dyslexia Detection** is an interactive, web-based screening platform designed for early, non-invasive dyslexia risk assessment in children. Built around gamified cognitive tasks, the system evaluates child interaction patterns during a letter-recognition and response game ("Hit or Miss") to identify visual, attentional, and phonological confusion indicators associated with dyslexia.

---

## Key Features

- 🎮 **Gamified Screening Interface**: Engaging interactive tasks designed for children on desktop and tablet devices to measure real-time performance without causing test anxiety.
- 📊 **Psychometric & Interaction Metrics**: Captures granular behavioural parameters, including reaction speed (`Avg_Clicks`), target accuracy (`Avg_Hits`), error frequency (`Avg_Misses`), accuracy rates, and miss-rate dynamics.
- 🤖 **Machine Learning Intelligence**: Powered by an optimized **Random Forest Classifier** trained on empirical desktop and tablet datasets (`Dyt-desktop.csv` & `Dyt-tablet.csv`).
- 🛡️ **Clinical Safety & Threshold Optimization**: Addresses dataset class imbalance with oversampling and customized decision thresholds (0.25 sensitivity cutoff), paired with clinical fallback rules to maximize screening sensitivity for high-risk detection.
- ⚡ **Modern Full-Stack Architecture**: Built with a responsive **React** frontend and a robust **Flask (Python)** REST API backend.

---

## Technical Stack

- **Frontend**: React, Vite, CSS3 / Custom Styling, Modern UI Design.
- **Backend**: Python 3.10+, Flask REST API.
- **Machine Learning**: Scikit-Learn, Pandas, NumPy 2.x, Joblib.

---

## How It Works

1. **Game Assessment**: The child completes interactive letter recognition tasks while the system tracks timing and click accuracy.
2. **Feature Extraction**: Interaction data is processed into key metric vectors (`Age`, `Gender`, `Avg_Clicks`, `Avg_Hits`, `Avg_Misses`, `Avg_Accuracy`, `Avg_Missrate`).
3. **ML Risk Inference**: The backend pipeline evaluates the feature vector through the Random Forest model and outputs an instant risk category (**"Dyslexic"** / **"Not Dyslexic"**).
4. **Actionable Insights**: Parents and educators receive immediate feedback to assist in seeking timely professional evaluation.

---

*This project serves as an early screening aid and is intended to support, not replace, formal clinical diagnosis by qualified professionals.*
