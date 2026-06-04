# 🔍 AIOps Anomaly Detection — End-to-End MLOps Pipeline on AWS

> An automated ML pipeline that trains an anomaly detection model on real IT operations metrics, deploys it via SageMaker, monitors for data drift, and triggers automatic retraining — fully orchestrated by AWS Step Functions with a GitHub Actions CI/CD gate.

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![AWS SageMaker](https://img.shields.io/badge/AWS-SageMaker-orange?logo=amazonaws)
![Step Functions](https://img.shields.io/badge/AWS-Step_Functions-orange?logo=amazonaws)
![MLflow](https://img.shields.io/badge/MLflow-2.x-blue?logo=mlflow)
![Evidently AI](https://img.shields.io/badge/Evidently_AI-drift_detection-purple)
![GitHub Actions](https://img.shields.io/badge/CI/CD-GitHub_Actions-black?logo=githubactions)
![Docker](https://img.shields.io/badge/Docker-containerised-blue?logo=docker)
![Built for](https://img.shields.io/badge/Built_for-MLA--C01-orange?logo=amazonaws)

---

## 1. Problem Statement

IT operations teams manage hundreds of services generating thousands of metrics every minute. Static threshold-based alerting — "alert if CPU > 80%" — misses complex, correlated anomalies and floods engineers with false positives during traffic spikes.

This project replaces static thresholds with a trained anomaly detection model that **learns what normal looks like** for a specific infrastructure and flags deviations that static rules would miss entirely. The model is trained on real Prometheus metrics exported from a production RAG system, making the training data authentic rather than synthetic.

The second problem is equally important: **models degrade silently**. Infrastructure behaviour changes over time — new services get added, traffic patterns shift, hardware is replaced. A model trained in January that has never been retrained will drift toward uselessness by June without anyone noticing. This pipeline detects that drift automatically and triggers retraining without human intervention.

---

## 2. Architecture Diagram

### 2a. High-Level System Topology

```mermaid
graph TD
    subgraph Data["Data Ingestion Layer"]
        P[Prometheus Metrics<br/>RAG Project] -->|export CSV| S3D[(S3: data/raw/)]
        L[HDFS Log Dataset<br/>LogHub GitHub] -->|upload| S3D
        S3D -->|S3 Event Notification| LMB[Lambda: Pipeline Trigger]
    end

    subgraph Training["Training Pipeline — AWS Step Functions"]
        LMB -->|start execution| SF[Step Functions<br/>State Machine]
        SF --> V[Step 1: Data Validation<br/>Lambda]
        V --> F[Step 2: Feature Engineering<br/>SageMaker Processing Job]
        F --> T[Step 3: Model Training<br/>SageMaker Training Job]
        T --> E[Step 4: Evaluation<br/>SageMaker Processing Job]
        E --> C{Step 5: Condition<br/>F1 > 0.80?}
        C -->|Yes| R[Step 6: Register Model<br/>SageMaker Model Registry]
        C -->|No| N[Step 6b: Notify Failure<br/>SNS → Slack]
        R --> ML[MLflow: Log Params<br/>Metrics + Artifacts]
    end

    subgraph Deploy["Deployment Layer"]
        R -->|Approved| CD[GitHub Actions CI/CD]
        CD -->|evaluate + gate| EP[SageMaker Endpoint<br/>ml.t2.medium]
        EP -->|wrap| API[FastAPI Inference API<br/>EC2 Free Tier]
    end

    subgraph Monitor["Monitoring & Drift Detection"]
        API -->|predictions| CW[CloudWatch<br/>Custom Metrics]
        API -->|features| MM[SageMaker Model Monitor<br/>Data Quality Baseline]
        CW --> AL[CloudWatch Alarms<br/>F1 Drop + Drift]
        MM --> EV[Evidently AI<br/>KS Drift Report]
        EV -->|drift detected| DL[Lambda: Drift Handler]
        AL --> DL
        DL -->|trigger retrain| SF
        DL -->|notify| SL[Slack Alert]
    end

    subgraph Observability["Observability"]
        CW --> GF[CloudWatch Dashboard]
        ML --> MU[MLflow UI<br/>Experiment Comparison]
    end

    style Data fill:#EBF5FB,stroke:#2196F3
    style Training fill:#EAF4EA,stroke:#4CAF50
    style Deploy fill:#FFF8E1,stroke:#FF9800
    style Monitor fill:#FCE4EC,stroke:#E91E63
    style Observability fill:#F3E5F5,stroke:#9C27B0
```

### 2b. LangGraph-Style Step Functions State Machine

```mermaid
stateDiagram-v2
    direction LR

    [*] --> DataValidation : S3 event triggers

    DataValidation --> FeatureEngineering : valid data
    DataValidation --> NotifyFailure : invalid data

    FeatureEngineering --> ModelTraining : features ready

    ModelTraining --> ModelEvaluation : training complete

    ModelEvaluation --> CheckMetrics : metrics computed

    state CheckMetrics <<choice>>
        CheckMetrics --> RegisterModel : F1 ≥ 0.80
        CheckMetrics --> NotifyFailure : F1 < 0.80

    RegisterModel --> DeployEndpoint : model approved

    DeployEndpoint --> MonitorDrift : endpoint live

    state MonitorDrift <<choice>>
        MonitorDrift --> [*] : no drift detected
        MonitorDrift --> DataValidation : drift detected → retrain

    NotifyFailure --> [*]
```

### 2c. Drift Detection → Retraining Sequence

```mermaid
sequenceDiagram
    participant MM as SageMaker<br/>Model Monitor
    participant EV as Evidently AI
    participant CW as CloudWatch Alarm
    participant LM as Lambda<br/>Drift Handler
    participant SF as Step Functions
    participant MR as Model Registry
    participant EP as SageMaker Endpoint

    MM->>EV: Weekly baseline comparison
    EV->>EV: Run KS test on feature distributions
    EV->>CW: Publish DriftScore metric

    alt Drift detected (p-value < 0.05)
        CW->>LM: Alarm triggers Lambda
        LM->>SF: Start retraining execution
        SF->>SF: Full pipeline (validate → train → evaluate)
        SF->>MR: Register new model version
        alt New model better than current
            MR->>EP: Update endpoint to new version
            LM->>LM: Notify Slack — retraining complete
        else New model worse
            MR->>MR: Keep current model in Production
            LM->>LM: Notify Slack — retrain failed, investigate
        end
    else No drift
        CW->>CW: Log — system healthy
    end
```

---

## 3. Key Features

| Feature | Implementation | Why It Matters |
|---|---|---|
| **Real training data** | Prometheus metrics from a live RAG system + HDFS ops logs | Not synthetic — every design decision has a real-world answer |
| **Two-model comparison** | Isolation Forest (baseline) vs XGBoost (upgraded) | Demonstrates model selection thinking, not just model running |
| **Automated ML pipeline** | AWS Step Functions state machine — 6 steps, conditional routing | Production pattern used at Dynatrace, Datadog, IBM |
| **CI/CD gate for models** | GitHub Actions blocks deployment if F1 < 0.80 on golden test set | Prevents silent model degradation reaching production |
| **Drift detection** | Evidently AI KS test + SageMaker Model Monitor baseline | Detects when infrastructure behaviour changes post-deployment |
| **Auto-retraining trigger** | CloudWatch Alarm → Lambda → Step Functions | Closed-loop MLOps — no human required for routine retraining |
| **Experiment tracking** | MLflow — params, metrics, artifacts, model comparison | Every training run is reproducible and comparable |
| **Model governance** | SageMaker Model Registry with Staging → Production promotion | Approval workflow before any model reaches production |
| **Observability** | CloudWatch dashboard + custom metrics + Slack alerting | Full visibility into pipeline health and model performance |
| **Cost-conscious design** | Endpoint terminated after validation — infrastructure as code | Total build cost: under $0.20 |

---

## 4. Screenshot Gallery

> All screenshots taken during live AWS execution. Resources terminated after capture to avoid ongoing charges. Infrastructure code in `/infra/` allows full reproduction.

### S3 Bucket Structure
![S3 bucket](screenshots/01_s3_bucket_structure.png)
*S3 bucket showing data/, artifacts/, and models/ prefixes with versioning enabled*

### Step Functions Execution — All Steps Completed
![Step Functions](screenshots/02_step_functions_execution.png)
*State machine visual with green checkmarks on all 6 steps — the most important screenshot for an MLOps role*

### SageMaker Training Job — Completed with Metrics
![Training Job](screenshots/03_sagemaker_training_job.png)
*Training job showing instance type (ml.m5.large), duration, S3 input/output paths, and final F1 metric*

### SageMaker Model Registry — Approved Model
![Model Registry](screenshots/04_model_registry_approved.png)
*Model version registered with Approved status after passing the F1 ≥ 0.80 condition step*

### MLflow Experiment Comparison — 3 Runs
![MLflow](screenshots/05_mlflow_experiment_comparison.png)
*Three training runs compared: Isolation Forest baseline vs XGBoost vs XGBoost with tuned threshold — F1, precision, recall logged for each*

### CloudWatch Dashboard — Custom Metrics
![CloudWatch](screenshots/06_cloudwatch_dashboard.png)
*Custom metrics: AnomalyDetectionF1, DataDriftScore, PipelineExecutionCount, ModelLatencyMs*

### GitHub Actions — CI Pipeline Passed
![CI/CD](screenshots/07_github_actions_passed.png)
*All steps green: evaluate model on golden test set → metrics pass gate → deployment approved*

### Evidently AI Drift Report
![Drift Report](screenshots/08_evidently_drift_report.png)
*Feature drift report showing distribution comparison between training baseline and current production data*

---

## 5. Tech Stack with Rationale

### Training & ML Pipeline

| Tool | Role | Why this instead of alternatives |
|---|---|---|
| **AWS Step Functions** | Pipeline orchestration | Native SageMaker integration — each ML step (Training, Evaluation, RegisterModel, Condition) is first-class. No server to manage vs Airflow. Event-driven vs Celery Beat. I already have an Airflow project — this shows I can choose the right tool. |
| **SageMaker Training Jobs** | Managed model training | Handles instance lifecycle, S3 I/O, and CloudWatch logging automatically. Frees training script from infrastructure concerns. |
| **SageMaker Model Registry** | Model versioning + approval | Staging → Production promotion workflow with metrics attached. Prevents untested models reaching production. |
| **MLflow** | Experiment tracking | Reproducible experiment comparison across hyperparameter sets. Model artifact versioning independent of SageMaker. |
| **scikit-learn** | Model implementation | Isolation Forest (unsupervised baseline) + XGBoost (supervised upgrade). Lightweight, no GPU required, reproducible. |

### Monitoring & Drift Detection

| Tool | Role | Why |
|---|---|---|
| **Evidently AI** | Statistical drift detection | KS test on feature distributions — detects when production data diverges from training baseline. Open source, no additional AWS cost. |
| **SageMaker Model Monitor** | Data quality monitoring | Computes statistics baseline on training data. Flags schema violations and distribution changes on incoming inference data. |
| **CloudWatch** | Custom metrics + alarms | Native AWS — no additional infrastructure. 10 custom metrics free tier. Alarm → Lambda → retraining trigger in one chain. |

### Deployment & Serving

| Tool | Role | Why |
|---|---|---|
| **SageMaker Endpoint** | Managed inference | Zero infrastructure management for model serving. Handles scaling, health checks, and rollback natively. |
| **FastAPI on EC2** | Inference API wrapper | Adds authentication, request validation, rate limiting, and structured logging on top of the SageMaker endpoint. EC2 t2.micro is free tier. |

### CI/CD & Infrastructure

| Tool | Role | Why |
|---|---|---|
| **GitHub Actions** | CI/CD pipeline | Triggers on push to `main`. Runs evaluation on golden test set. Blocks deployment if metrics drop below threshold. |
| **AWS CDK (Python)** | Infrastructure as Code | Define all AWS resources in Python — the same language as the ML code. CloudFormation generated automatically. |
| **Docker + ECR** | Training container | Custom training container with pinned dependencies. Stored in ECR (500MB free). Ensures reproducibility across environments. |

---

## 6. How to Run

### Prerequisites

```bash
# Required
Python 3.11+
AWS CLI configured (aws configure)
Docker
Node.js 18+ (for AWS CDK)

# Install AWS CDK
npm install -g aws-cdk

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Step 0 — Set billing alarm first (non-negotiable)

```bash
# Protects against unexpected charges during setup
aws cloudwatch put-metric-alarm \
  --alarm-name "AIOps-Billing-Alert" \
  --alarm-description "Alert if AWS charges exceed $1" \
  --metric-name EstimatedCharges \
  --namespace AWS/Billing \
  --statistic Maximum \
  --period 21600 \
  --threshold 1.0 \
  --comparison-operator GreaterThanThreshold \
  --alarm-actions arn:aws:sns:us-east-1:YOUR_ACCOUNT:billing-alert \
  --dimensions Name=Currency,Value=USD
```

### Step 1 — Deploy infrastructure

```bash
cd infra/
cdk bootstrap    # only needed once per AWS account/region
cdk deploy       # creates S3 buckets, IAM roles, Lambda, Step Functions

# Expected output:
# ✅  AIOpsStack
# Outputs:
#   DataBucketName: sathwik-aiops-data-xxxx
#   ArtifactsBucketName: sathwik-aiops-artifacts-xxxx
#   PipelineArn: arn:aws:states:ap-south-1:...
```

### Step 2 — Prepare and upload training data

```bash
# Export Prometheus metrics from your RAG project
python src/data/export_prometheus.py \
  --prometheus-url http://localhost:9090 \
  --output data/raw/prometheus_metrics.csv

# Download HDFS log dataset
python src/data/download_loghub.py --dataset HDFS

# Label and upload to S3
python src/data/prepare_dataset.py \
  --input data/raw/ \
  --output data/processed/ \
  --upload-to-s3

# This triggers the Step Functions pipeline automatically via S3 event
```

### Step 3 — Monitor pipeline execution

```bash
# Watch the Step Functions execution in real time
aws stepfunctions list-executions \
  --state-machine-arn $(cat .env | grep PIPELINE_ARN | cut -d= -f2) \
  --status-filter RUNNING

# Or open AWS Console → Step Functions → your state machine
# Watch the visual graph update in real time
```

### Step 4 — View experiment results in MLflow

```bash
# Start MLflow UI (local)
mlflow ui --port 5000

# Open http://localhost:5000
# Compare all training runs, select best model
```

### Step 5 — Deploy and validate (then terminate)

```bash
# Promote model from Staging to Production in Model Registry
python src/deploy/promote_model.py --version 1 --stage Production

# Deploy endpoint (starts billing — terminate within 30 minutes)
python src/deploy/deploy_endpoint.py --endpoint-name aiops-anomaly-detector

# Run validation
python src/deploy/validate_endpoint.py

# Take screenshot of endpoint in AWS Console

# TERMINATE ENDPOINT (critical — stops billing)
python src/deploy/terminate_endpoint.py --endpoint-name aiops-anomaly-detector

# Verify terminated
aws sagemaker list-endpoints --status-equals InService
# → Should return empty
```

### Step 6 — Run drift detection locally

```bash
# Generate Evidently drift report
python src/monitoring/generate_drift_report.py \
  --reference data/processed/train.csv \
  --current data/processed/recent.csv \
  --output reports/drift_report.html

# Open reports/drift_report.html in browser
# Screenshot the drift visualization
```

### Running without AWS (local mode)

```bash
# All pipeline stages can run locally for development
python src/pipeline/run_local.py --mode full

# Uses local MLflow, local ChromaDB-exported metrics
# No AWS charges at all
# Use this for development, AWS only for final validation + screenshots
```

---

## 7. Cost Analysis

### Actual build cost of this project

| Service | Usage | Cost |
|---|---|---|
| S3 (storage) | ~50MB data + artifacts | $0.00 (free tier: 5GB) |
| IAM roles and policies | All configuration | $0.00 (always free) |
| Lambda (pipeline trigger + drift handler) | ~20 invocations | $0.00 (1M free/month) |
| Step Functions | ~10 executions, ~60 state transitions | $0.00 (4,000 free/month) |
| CloudWatch (alarms + dashboard) | 5 custom metrics, 3 alarms | $0.00 (10 metrics free) |
| SageMaker Training Job | 1 hour on ml.m5.large | $0.115 |
| SageMaker Processing Job (evaluation) | 30 min on ml.t3.medium | $0.025 |
| SageMaker Endpoint | 30 min on ml.t2.medium (terminated after screenshot) | $0.028 |
| SageMaker Model Monitor (1 baseline job) | 15 min on ml.t3.medium | $0.012 |
| ECR (Docker image storage) | ~200MB training container | $0.00 (500MB free) |
| **Total** | | **$0.18** |

### Cost at production scale (for context)

| Scenario | Monthly estimate |
|---|---|
| Development (train weekly, endpoint off) | ~$5/month |
| Small production (endpoint running 8hr/day) | ~$35/month |
| Full production (24/7 endpoint + daily retraining) | ~$120/month |
| With Reserved Instance pricing (1-year commit) | ~$80/month |

### Cost optimisation decisions made in this project

1. **Spot instances for training** — `use_spot_instances=True` in SageMaker Training Job config. Up to 90% cheaper. Checkpoint to S3 every 5 minutes to handle interruptions.
2. **Serverless inference** — For this use case (infrequent anomaly detection queries), SageMaker Serverless Inference would cost ~$3/month vs $40/month for a persistent endpoint.
3. **Terminate endpoints after validation** — Never leave an endpoint running without traffic. No active endpoint = no billing.
4. **S3 lifecycle policy** — Move training artifacts older than 90 days to S3 Glacier (~$0.004/GB/month vs $0.023/GB/month for Standard).

---

## 8. Design Decisions

See [`docs/design.md`](docs/design.md) for the full decision log. Key decisions:

### Why Isolation Forest before XGBoost?

Always start simple. Isolation Forest is unsupervised — it needs no labels and can identify anomalies purely from the distribution of the training data. The baseline F1 of 0.73 on the labelled test set proved the approach was viable before committing to the complexity of XGBoost with manual labelling. The XGBoost model reached F1 of 0.89 on the same test set — a clear improvement, but you only know it's an improvement because you ran the baseline first.

### Why Step Functions instead of Airflow?

I already have an Apache Airflow orchestration project (Multi-Agent IT Ops Assistant). Using Step Functions here demonstrates that I can choose the right tool for the context rather than defaulting to one solution. Step Functions has native first-class integrations for SageMaker Training, Processing, and Model Registry steps — no custom operators required. For a pipeline that runs on-demand via S3 events rather than on a schedule, Step Functions' event-driven model is cleaner than Airflow's DAG-based scheduling.

### Why Evidently AI for drift detection instead of SageMaker Model Monitor alone?

SageMaker Model Monitor excels at detecting data quality issues (missing values, schema violations, statistical distribution changes). Evidently AI adds feature-level drift attribution — it tells you *which* features drifted and *by how much*, not just that drift occurred. The combination gives full coverage: Model Monitor for production data quality, Evidently for root-cause drift analysis.

### Why not use SageMaker Pipelines instead of Step Functions?

SageMaker Pipelines is the natural choice for ML workflows staying entirely within SageMaker. Step Functions was chosen here because the retraining trigger originates outside SageMaker (CloudWatch Alarm → Lambda) and the pipeline needs to integrate with non-SageMaker steps (Evidently AI processing, Slack notifications, MLflow logging). Step Functions handles cross-service orchestration more cleanly than SageMaker Pipelines.

### Why F1 as the primary metric over accuracy?

The HDFS log dataset is heavily imbalanced — roughly 97% normal, 3% anomalous. Accuracy of 97% is trivially achieved by predicting "normal" for every sample. F1 balances precision (false alarm rate) and recall (missed anomaly rate) — both matter for an ops team. Missing a real anomaly costs SLA. Flooding engineers with false positives causes alert fatigue. F1 optimises the right trade-off.

---

## 9. MLA-C01 Exam Coverage

This project directly covers all 5 domains of the AWS Certified Machine Learning Engineer – Associate exam:

| Exam Domain | Weight | Coverage in This Project |
|---|---|---|
| **Domain 1: Data Ingestion and Transformation** | 28% | S3 data lake structure, Glue/Lambda data validation, feature engineering as SageMaker Processing Job, S3 event notifications as pipeline trigger |
| **Domain 2: ML Model Development** | 26% | SageMaker Training Jobs, built-in algorithm (XGBoost) and custom script mode, hyperparameter tuning, MLflow experiment tracking, model evaluation with custom metrics |
| **Domain 3: Deployment and Orchestration** | 22% | SageMaker real-time endpoint, Model Registry staging workflow, Step Functions state machine, GitHub Actions CI/CD gate, AWS CDK infrastructure as code |
| **Domain 4: ML Solution Monitoring and Maintenance** | 14% | SageMaker Model Monitor data quality baseline, Evidently AI drift detection, CloudWatch custom metrics and alarms, auto-retraining trigger loop |
| **Domain 5: Securing ML Solutions** | 10% | IAM execution roles with least-privilege S3 access, VPC configuration for SageMaker, secrets in AWS Secrets Manager, CloudTrail audit logging |

---

## 10. Roadmap

### Phase 2 — Deeper MLOps

- [ ] Replace Isolation Forest with an LSTM Autoencoder for temporal anomaly detection (time-series aware)
- [ ] Add SageMaker Hyperparameter Tuning Job (Bayesian optimisation) — currently hyperparameters are manually set
- [ ] Implement A/B testing via SageMaker Production Variants — split traffic between current and challenger model
- [ ] Add SageMaker Clarify for bias detection on the training dataset

### Phase 3 — Scale

- [ ] Migrate from SageMaker real-time endpoint to SageMaker Serverless Inference (auto-scales to zero — ~$3/month vs $40/month)
- [ ] Add Kinesis Data Streams for real-time metric ingestion (replace batch S3 export with streaming)
- [ ] Implement feature store using SageMaker Feature Store — online store for inference, offline store for training
- [ ] Multi-model endpoint — host anomaly detectors for multiple infrastructure components on one endpoint

### Phase 4 — Production Hardening

- [ ] Cross-region disaster recovery for the pipeline using EventBridge replication
- [ ] VPC endpoint for all SageMaker API calls (zero internet traffic for training and inference)
- [ ] LangSmith-style tracing for pipeline step debugging
- [ ] Integration with PagerDuty for P1 anomaly escalation

---

## 📁 Project Structure

```
aiops-anomaly-detection/
├── src/
│   ├── data/
│   │   ├── export_prometheus.py      # Export Prometheus metrics to CSV
│   │   ├── download_loghub.py        # Fetch HDFS log dataset
│   │   └── prepare_dataset.py        # Label + feature engineering + S3 upload
│   ├── training/
│   │   ├── train_isolation_forest.py # Baseline model
│   │   ├── train_xgboost.py          # Upgraded model
│   │   └── evaluate.py               # F1, precision, recall computation
│   ├── pipeline/
│   │   ├── step_functions_def.json   # State machine definition
│   │   └── run_local.py              # Local pipeline runner (no AWS cost)
│   ├── deploy/
│   │   ├── promote_model.py          # Staging → Production in Model Registry
│   │   ├── deploy_endpoint.py        # Create SageMaker endpoint
│   │   ├── validate_endpoint.py      # Run golden test set against endpoint
│   │   └── terminate_endpoint.py     # Delete endpoint (stop billing)
│   └── monitoring/
│       ├── baseline.py               # Compute Model Monitor baseline
│       ├── generate_drift_report.py  # Evidently AI drift analysis
│       └── drift_handler.py          # Lambda function: drift → retrain
├── infra/
│   ├── app.py                        # CDK app entry point
│   ├── s3_stack.py                   # Data + artifact + model buckets
│   ├── iam_stack.py                  # SageMaker execution roles
│   ├── lambda_stack.py               # Trigger + drift handler Lambdas
│   ├── stepfunctions_stack.py        # Pipeline state machine
│   └── monitoring_stack.py           # CloudWatch alarms + dashboard
├── dags/
│   └── weekly_drift_check.py         # Airflow DAG: scheduled drift audit
├── golden_test_set/
│   └── labeled_anomalies.csv         # 200 labeled examples for CI gate
├── screenshots/                      # AWS Console screenshots (evidence)
├── reports/                          # Evidently AI drift reports
├── docs/
│   ├── design.md                     # 15 architectural decisions
│   ├── cost_analysis.md              # Detailed cost breakdown
│   └── mla_c01_mapping.md            # Exam domain coverage
├── .github/
│   └── workflows/
│       └── ml_pipeline.yml           # CI/CD: evaluate + gate + deploy
├── requirements.txt
├── .env.example
├── Dockerfile                        # Training container
└── README.md
```

---

## 🚀 Quick Start (5 minutes)

```bash
# 1. Clone
git clone https://github.com/yourusername/aiops-anomaly-detection
cd aiops-anomaly-detection

# 2. Install
pip install -r requirements.txt

# 3. Run fully local (no AWS, no cost)
python src/pipeline/run_local.py --mode full --no-aws

# 4. View results
mlflow ui --port 5000
# → http://localhost:5000
```

---

## 📝 License

MIT License — see [LICENSE](LICENSE)

---

*Built by [Sathwik Bidayath](https://linkedin.com/in/yourprofile) ·

