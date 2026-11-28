# FinGuard AI — Real-Time Payment Fraud Detection & Risk Scoring System

An end-to-end FinTech risk scoring engine and interactive Streamlit dashboard developed for real-time digital payment fraud detection.

- **Live Dashboard:** https://ai-payment-fraud-detection.streamlit.app
- **Champion Model:** Random Forest Classifier (F1-Score: 0.8974, Precision: 92.10%, ROC-AUC: 0.9820) trained on 100,000 PaySim transactions.

## Key Features
- **3-Tier Dynamic Risk Scoring (0–100):** Automated triage into Allow, Step-Up Verification, and High-Risk Alert queues.
- **Configurable Alert Threshold:** Interactive sidebar slider (0.10 to 0.95) to calibrate fraud sensitivity.
- **Explainable AI (XAI):** Factor-level breakdown chart showing exact risk drivers per transaction.
- **Live Audit Database & Batch Scoring:** SQLite persistence for transaction/alert logs alongside bulk CSV analysis and a 7-model benchmark.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
