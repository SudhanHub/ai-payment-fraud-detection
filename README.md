<img width="1903" height="898" alt="image" src="https://github.com/user-attachments/assets/959cc915-9e5e-44f7-b2ad-2354c67778b1" /># FinGuard AI — Real-Time Payment Fraud Detection & Risk Scoring System

Academic prototype built for the MBA (AI & ML) program at Dr. D. Y. Patil Vidyapeeth, Centre For Online Learning (DPU COL), Pune, in industry collaboration with Enterslice, Noida (facilitated via Qollabb).

> **Prototype Notice:** This system is trained and evaluated on the **synthetic PaySim dataset (100,000 rows)**. It is an academic demonstration prototype, not a production-ready banking system. Probability outputs are uncalibrated and mapped onto a 0–100 risk score.

## Key Features
- **Hybrid Risk Scoring:** Combines the uncalibrated Random Forest probability with domain heuristic risk factors using `max(model_prob, heuristic_prob)`.
- **Dynamic 3-Tier Triage (Configurable Cutoff 0.10–0.95, Default 0.50):**
  - `0–29`: **LOW** (`ALLOW TRANSACTION`)
  - `30 to Cutoff−1`: **MEDIUM** (`STEP-UP OTP VERIFICATION`)
  - `≥ Cutoff`: **HIGH** (`BLOCK / FLAG FOR REVIEW`)
- **Explainable AI & Audit Log:** Real-time risk factor breakdown, batch CSV scoring, 7-model benchmarking tab, and single-node SQLite audit logging (`fraud_system.db`).

## Live Prototype
- **Streamlit App:** https://ai-payment-fraud-detection.streamlit.app
- **GitHub Repository:** https://github.com/SudhanHub/ai-payment-fraud-detection

## Run Locally
```bash
pip install -r requirements.txt
python -m streamlit run app.py
