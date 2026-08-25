# Bank Term-Deposit Prediction — End-to-End MLOps Pipeline

## 1. Problem
A bank runs marketing campaigns offering term deposits, but only ~11% of
contacted clients subscribe. Calling everyone is expensive. This project
builds an ML model that scores each client's probability of subscribing so
the bank can target only high-propensity clients — reducing cost and
raising conversion.

## 2. Model
- **Data**: `bank-additional.csv` (4,119 clients, 20 features, target `y`).
- **Key decisions**:
  - Dropped `duration` — it is only known *after* a call, so using it to
    decide whom to call would be data leakage.
  - `pdays = 999` (never contacted) converted to a binary
    `previously_contacted` flag.
  - One-hot encoding for 10 categorical features, scaling for numerics,
    all wrapped in a single sklearn `Pipeline` (so the exact same
    preprocessing runs at inference time).
- **Model selection**: Logistic Regression vs Random Forest vs Gradient
  Boosting, compared by 5-fold CV ROC-AUC, with every run tracked in
  **MLflow**. **Random Forest** won (CV ROC-AUC ≈ 0.77); all three were
  within noise of each other. The raw data is validated by 8 **Great
  Expectations** checks before training.
- **Results (held-out 20% test set)**: ROC-AUC = 0.7702, Average Precision =
  0.4355. Business view: calling only the **top 20%** of scored clients
  captures **~62% of all subscribers** (~3.1× lift over random calling).
- Trained pipeline saved as `model.joblib`.

## 3. Files
| File | Purpose |
|---|---|
| `model_training.ipynb` / `train_model.py` | EDA, preprocessing, model training & evaluation |
| `model.joblib` | Saved sklearn pipeline (preprocessing + model) |
| `app.py` | FastAPI REST API serving predictions |
| `Dockerfile` | Container definition |
| `requirements.txt` | Python dependencies |
| `sample_request.json` | Example inference payload |

## 4. Run locally (no Docker)
```bash
pip install -r requirements.txt
python train_model.py            # retrains and saves model.joblib
uvicorn app:app --host 0.0.0.0 --port 8000
# Interactive docs: http://localhost:8000/docs
```

## 5. Docker
```bash
# Build the image
docker build -t bank-deposit-api .

# Run the container
docker run -d -p 8000:8000 --name bank-api bank-deposit-api

# Test
curl http://localhost:8000/
curl -X POST http://localhost:8000/predict \
     -H "Content-Type: application/json" \
     -d @sample_request.json
```

## 6. AWS EC2 deployment
1. **Launch instance**: EC2 → Launch → Ubuntu, `t3.micro`
   (free tier). Create/download a key pair (`.pem` file).
2. **Security group**: allow inbound **SSH (22)** from your IP and
   **Custom TCP 8000** from `0.0.0.0/0`.
3. **Connect**:
   ```bash
   chmod 400 mykey.pem
   ssh -i mykey.pem ubuntu@<EC2-PUBLIC-IP>
   ```
4. **Install Docker on the instance**:
   ```bash
   sudo apt update && sudo apt install -y docker.io
   sudo usermod -aG docker ubuntu && newgrp docker
   ```
5. **Transfer the project** (either way works):
   - `scp -i mykey.pem -r ./project ubuntu@<EC2-PUBLIC-IP>:~/` , or
   - push the image to Docker Hub locally
     (`docker tag bank-deposit-api <user>/bank-deposit-api &&
     docker push <user>/bank-deposit-api`) and `docker pull` it on EC2.
6. **Build & run on EC2**:
   ```bash
   cd project
   docker build -t bank-deposit-api .
   docker run -d -p 8000:8000 --restart unless-stopped bank-deposit-api
   ```

## 7. Test the live endpoint
```bash
# Health check
curl http://<EC2-PUBLIC-IP>:8000/

# Prediction (Postman: POST, Body -> raw JSON, paste sample_request.json)
curl -X POST http://<EC2-PUBLIC-IP>:8000/predict \
     -H "Content-Type: application/json" \
     -d @sample_request.json
```

### Sample response
```json
{
  "subscription_probability": 0.1537,
  "prediction": "no",
  "recommend_contact": false
}
```
A "warm lead" (e.g. `poutcome = "success"`, `pdays = 6`, low `euribor3m`)
returns a much higher probability and `recommend_contact: true` —
consistent with local predictions, verifying the deployment.
