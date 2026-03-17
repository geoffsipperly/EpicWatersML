# Epic Waters MLOps Implementation Plan

## Executive Summary

This plan transforms your manual ML workflow into an automated, scalable pipeline capable of handling 10,000+ images while minimizing manual effort. The system leverages your existing Apple Silicon Mac, open-source tools, and Supabase backend to create a continuous improvement loop from user corrections back to production models.

**Estimated Cost**: $5-50/month (scales with data volume)
**Timeline**: 3 phases over 4 months
**Effort**: ~85-115 hours total (spread over 16 weeks)

---

## Current State Analysis

### What's Working
✅ **Excellent Data Collection**: iOS app captures both initial predictions AND user corrections via CatchReportPicMemo
✅ **Cloud Sync**: Data uploads to Supabase via upload-catch-reports-v3 endpoint
✅ **Good Training Scripts**: Functional train/export scripts for YOLOv8 and ViT models
✅ **Working Models**: v4 detector with 0.59 scaling factor and 11.7 ppi calibration

### Pain Points
❌ **Manual Everything**: Data export, training, validation, deployment all manual
❌ **No Versioning**: Ad-hoc folder names (v3, v4, v42), no systematic tracking
❌ **No Monitoring**: Can't track model performance drift over time
❌ **Slow Iteration**: Takes hours to go from corrections → retrained model
❌ **No Experiment Tracking**: Hard to compare model versions or reproduce results

---

## Target Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    iOS APP (EpicWaters)                     │
│     Users correct predictions → CatchReportPicMemo         │
└─────────────────────┬───────────────────────────────────────┘
                      │ Supabase Sync (automatic)
                      ▼
┌─────────────────────────────────────────────────────────────┐
│                  SUPABASE (Cloud Backend)                   │
│         catch_reports table with corrections data           │
└─────────────────────┬───────────────────────────────────────┘
                      │ Nightly ingestion (automated)
                      ▼
┌─────────────────────────────────────────────────────────────┐
│            DATA PIPELINE (EpicWatersML + DVC)               │
│  • Ingest from Supabase                                     │
│  • Deduplicate & validate                                   │
│  • Version with DVC → Cloudflare R2/S3                      │
└─────────────────────┬───────────────────────────────────────┘
                      │ Weekly or drift-triggered
                      ▼
┌─────────────────────────────────────────────────────────────┐
│        TRAINING PIPELINE (MLflow + Local Mac)               │
│  • Train YOLOv8 detector (MPS GPU)                          │
│  • Train ViT species classifier                             │
│  • Train ViT sex classifier                                 │
│  • Track experiments in MLflow                              │
└─────────────────────┬───────────────────────────────────────┘
                      │ Automated validation
                      ▼
┌─────────────────────────────────────────────────────────────┐
│          VALIDATION & DEPLOYMENT                            │
│  • Performance benchmarks                                   │
│  • Regression tests                                         │
│  • Export to CoreML                                         │
│  • Human approval → App Store release                       │
└─────────────────────────────────────────────────────────────┘
```

---

## Implementation: Phase 1 - Foundation (Weeks 1-4)

**Goal**: Eliminate manual toil, establish core workflows

### Week 1: Infrastructure Setup

**Tasks:**
- [ ] Install DVC and configure Cloudflare R2 remote storage
  ```bash
  pip install dvc[s3] mlflow
  cd /Users/geoffsipperly/dev/EpicWatersML
  dvc init
  dvc remote add -d r2 s3://epicwaters-ml-data
  ```
- [ ] Set up MLflow tracking server (local)
  ```bash
  mlflow server --host 127.0.0.1 --port 5000
  ```
- [ ] Create directory structure:
  ```
  EpicWatersML/
  ├── data/
  │   ├── raw/user_corrections/     # From Supabase
  │   ├── raw/roboflow/             # Manual annotations
  │   ├── processed/                # Cleaned data
  │   └── datasets/                 # Versioned snapshots (DVC tracked)
  ├── scripts/
  │   ├── data_pipeline/
  │   ├── training/
  │   ├── validation/
  │   ├── export/
  │   └── monitoring/
  ├── configs/
  │   ├── detector_config.yaml
  │   ├── species_config.yaml
  │   └── sex_config.yaml
  └── mlruns/                       # MLflow experiments
  ```

**Deliverables:**
- DVC initialized and tested (push/pull from R2)
- MLflow accessible at http://localhost:5000
- Directory structure created

---

### Week 2: Data Pipeline

**Tasks:**
- [ ] Create `scripts/data_pipeline/ingest_supabase.py`
  - Fetch catch_reports with corrections from Supabase
  - Download base64 photos to `data/raw/user_corrections/YYYY-MM-DD/`
  - Save metadata CSV with initial vs corrected values
  - Environment variables: SUPABASE_URL, SUPABASE_SERVICE_KEY

- [ ] Create `scripts/data_pipeline/prepare_datasets.py`
  - Deduplicate images by hash
  - Validate annotations (bounding boxes, class labels)
  - Split train/val/test (80/15/5)
  - Generate YOLOv8 format for detector
  - Generate ImageFolder format for species/sex classifiers
  - Track with DVC

- [ ] Create `scripts/data_pipeline/quality_gates.py`
  - Check image integrity (corrupted files)
  - Detect blurry images (Laplacian variance)
  - Check brightness/contrast
  - Validate class balance
  - Flag quality issues

**Deliverables:**
- Can ingest data from Supabase automatically
- Dataset preparation with quality checks
- First DVC-versioned dataset (v5 or v6)

**Test:**
```bash
python scripts/data_pipeline/ingest_supabase.py
python scripts/data_pipeline/prepare_datasets.py --version v6
dvc push
git add data/datasets/v6.dvc
git commit -m "Dataset v6: 300+ images"
```

---

### Week 3: Training Pipeline Integration

**Tasks:**
- [ ] Create `configs/detector_config.yaml`
  ```yaml
  model: yolov8n.pt
  data_yaml: data/datasets/v6/yolo_detection/data.yaml
  epochs: 50
  batch: 16
  imgsz: 640
  optimizer: AdamW
  thresholds:
    min_map50: 0.85
  ```

- [ ] Refactor `train_fish_detector_v4.py` → `scripts/training/train_detector_mlflow.py`
  - Load config from YAML
  - Start MLflow run with tracking
  - Log parameters, metrics, artifacts
  - Save best model to MLflow registry
  - Only register if mAP50 > threshold

- [ ] Create similar trainers for species and sex:
  - `scripts/training/train_species_mlflow.py`
  - `scripts/training/train_sex_mlflow.py`

**Deliverables:**
- All training scripts integrated with MLflow
- Config-driven hyperparameters
- Experiments tracked and comparable in MLflow UI

**Test:**
```bash
mlflow server --host 127.0.0.1 --port 5000 &
python scripts/training/train_detector_mlflow.py --config configs/detector_config.yaml --data-version v6
# Open http://localhost:5000 to view experiment
```

---

### Week 4: Validation & Export

**Tasks:**
- [ ] Create `scripts/validation/validate_model.py`
  - Performance check: Compare to baseline metrics
  - Regression test: No degradation on golden dataset
  - Calibration check: Verify pixelsPerInch still optimal
  - Inference speed: Ensure <100ms on device
  - Edge cases: Test difficult images
  - Generate validation report

- [ ] Enhance `scripts/export/export_to_coreml.py`
  - Export only models that passed validation
  - Create release directory with timestamp
  - Generate deployment README
  - Tag Git release
  - Copy models to organized structure

- [ ] Create `scripts/train_all_models.sh` orchestration script
  ```bash
  #!/bin/bash
  # End-to-end pipeline
  set -e
  source vitenv/bin/activate

  # 1. Ingest data
  python scripts/data_pipeline/ingest_supabase.py

  # 2. Prepare datasets
  DATA_VERSION=$(date +%Y%m%d)
  python scripts/data_pipeline/prepare_datasets.py --version $DATA_VERSION

  # 3. DVC tracking
  dvc add data/datasets/$DATA_VERSION
  dvc push

  # 4. Train models
  python scripts/training/train_detector_mlflow.py --data-version $DATA_VERSION
  python scripts/training/train_species_mlflow.py --data-version $DATA_VERSION
  python scripts/training/train_sex_mlflow.py --data-version $DATA_VERSION

  # 5. Validate
  python scripts/validation/validate_model.py

  # 6. Export if validation passed
  if [ $? -eq 0 ]; then
    python scripts/export/export_to_coreml.py
  fi
  ```

**Deliverables:**
- Complete validation suite
- Automated CoreML export
- Single command to run entire pipeline

**Test:**
```bash
./scripts/train_all_models.sh
# Should produce validated .mlpackage files in releases/YYYYMMDD/
```

---

## Implementation: Phase 2 - Automation (Weeks 5-8)

**Goal**: Fully automated retraining with minimal manual intervention

### Week 5: Orchestration

**Tasks:**
- [ ] Choose orchestration approach:
  - **Option A (Recommended)**: Cron-based with bash script
    ```bash
    crontab -e
    # Add: 0 2 * * 0 cd /Users/geoffsipperly/dev/EpicWatersML && ./scripts/train_all_models.sh >> logs/training_$(date +\%Y\%m\%d).log 2>&1
    ```
  - **Option B**: GitHub Actions with self-hosted runner
  - **Option C**: Prefect for advanced workflow management

- [ ] Add error notifications
  - Email alerts on failure
  - Slack webhook integration
  - Log aggregation

- [ ] Create `scripts/orchestration/check_retrain_trigger.py`
  - Check if 100+ new corrections since last training
  - Check if 30+ days since last training
  - Check for data drift
  - Trigger training if any condition met

**Deliverables:**
- Automated weekly training (zero manual intervention)
- Alert system for failures
- Smart retraining triggers

---

### Week 6: Model Registry

**Tasks:**
- [ ] Set up MLflow Model Registry
  ```python
  # Promote models through stages
  client = mlflow.tracking.MlflowClient()
  client.transition_model_version_stage(
      name="fish_detector",
      version=5,
      stage="Production"
  )
  ```

- [ ] Implement promotion workflow:
  - None → Staging (after validation passes)
  - Staging → Production (after human approval)
  - Tag with data version, metrics, date

- [ ] Create model comparison reports
  - Side-by-side metrics
  - Performance on test set
  - Inference speed comparison

**Deliverables:**
- Formal model versioning system
- Clear promotion workflow
- Archived history of all models

---

### Week 7: Monitoring Dashboard

**Tasks:**
- [ ] Create `scripts/monitoring/dashboard.py` with Streamlit
  - Overall metrics: Total catches, correction rate, length MAE
  - Species accuracy over time (daily chart)
  - Length error distribution
  - Most common corrections
  - Device-specific performance
  - Real-time data from Supabase

- [ ] Create `scripts/monitoring/detect_drift.py`
  - Kolmogorov-Smirnov test for distribution shift
  - Compare recent images to baseline
  - Alert if significant drift detected

- [ ] Create `scripts/monitoring/performance_drift.py`
  - Track accuracy degradation over time
  - Compare last 7 days to baseline
  - Alert if accuracy drops >5%

**Deliverables:**
- Live dashboard at http://localhost:8501
- Automated drift detection
- Performance monitoring

**Test:**
```bash
streamlit run scripts/monitoring/dashboard.py
```

---

### Week 8: Auto-Calibration & Refinement

**Tasks:**
- [ ] Create `scripts/monitoring/auto_calibrate.py`
  - Recalculate optimal pixelsPerInch from corrections
  - Detect if drift >5% from current value
  - Generate recommendation report
  - Auto-update config if approved

- [ ] Create `scripts/monitoring/analyze_corrections.py`
  - Identify systematic errors (species confusion matrix)
  - Analyze length errors by species
  - Device-specific issues
  - Generate actionable insights

- [ ] Document workflows in README
  - How to add new training data
  - How to approve model releases
  - How to investigate errors
  - Emergency rollback procedure

**Deliverables:**
- Continuous calibration system
- Correction pattern analysis
- Complete documentation

---

## Implementation: Phase 3 - Advanced Features (Weeks 9-16)

**Goal**: Intelligent automation and continuous improvement

### Weeks 9-10: Hyperparameter Tuning

**Tasks:**
- [ ] Integrate Optuna with MLflow
  ```python
  import optuna

  def objective(trial):
      config = {
          "lr": trial.suggest_loguniform("lr", 1e-5, 1e-3),
          "batch_size": trial.suggest_categorical("batch_size", [8, 16, 32])
      }
      results = train_model(config)
      return results["mAP50"]

  study = optuna.create_study(direction="maximize")
  study.optimize(objective, n_trials=20)
  ```

- [ ] Define search spaces for each model
- [ ] Run quarterly tuning studies
- [ ] Track best configurations

**Deliverables:**
- Automated hyperparameter optimization
- Improved baseline performance

---

### Weeks 11-12: Active Learning

**Tasks:**
- [ ] Identify low-confidence predictions
- [ ] Prioritize hard examples for annotation
- [ ] Auto-upload to Roboflow for review
- [ ] Close the feedback loop

**Deliverables:**
- Smart annotation prioritization
- Reduced manual labeling effort

---

### Weeks 13-14: A/B Testing Framework

**Tasks:**
- [ ] Deploy model inference to Supabase Edge Functions
- [ ] Run shadow deployments (both old and new models)
- [ ] Compare predictions to user corrections
- [ ] Build champion/challenger framework

**Deliverables:**
- Server-side A/B testing (workaround for no OTA updates)
- Data-driven model selection

---

### Weeks 15-16: Cost Optimization & Documentation

**Tasks:**
- [ ] Optimize storage (DVC garbage collection)
- [ ] Compress old datasets
- [ ] Review compute costs
- [ ] Final documentation polish
- [ ] Create video walkthrough

**Deliverables:**
- Optimized cost structure
- Complete system documentation

---

## Technology Stack

| Component | Tool | Why |
|-----------|------|-----|
| **Data Versioning** | DVC | Git-like workflow, works with S3/R2, handles large files |
| **Experiment Tracking** | MLflow | Open-source, industry standard, model registry |
| **Storage** | Cloudflare R2 | Cheap (~$5/mo), no egress fees, S3-compatible |
| **Training Compute** | Local Mac (MPS) | Free, fast enough, no data transfer |
| **Orchestration** | Bash + Cron | Simple, reliable, easy to debug |
| **Monitoring** | Streamlit | Quick to build, Python-native, interactive |
| **Backend** | Supabase (existing) | Already integrated, provides data source |

---

## Cost Breakdown

| Item | Provider | Monthly Cost |
|------|----------|--------------|
| Data Storage (20GB) | Cloudflare R2 | $5-10 |
| Compute (Training) | Local Mac | $0 (electricity ~$5) |
| MLflow Server | Self-hosted | $0 |
| Supabase | Existing plan | $0-25 |
| GitHub Actions | Self-hosted runner | $0 |
| **TOTAL** | | **$5-40/month** |

Scales linearly with data volume. At 10,000 images (~50GB), estimate $20-50/month.

---

## Success Metrics

| Metric | Baseline (Now) | Phase 1 Target | Phase 2 Target | Phase 3 Target |
|--------|----------------|----------------|----------------|----------------|
| **Species Accuracy** | ~75% | 80% | 85% | 90% |
| **Length MAE** | 7.1 inches | 6.0 inches | 5.0 inches | 4.0 inches |
| **Correction Rate** | ~30% | 20% | 15% | 10% |
| **Dataset Size** | 276 images | 1,000 | 5,000 | 10,000+ |
| **Time to Retrain** | 4+ hours manual | 2 hours automated | 1 hour | 1 hour |
| **Manual Effort/Week** | 8+ hours | 2 hours | 30 min | 15 min |

---

## Risk Mitigation

| Risk | Impact | Mitigation |
|------|--------|------------|
| Bad model in production | HIGH | Multi-stage validation, human approval, staged rollout |
| Data pipeline failure | MEDIUM | Automated alerts, retry logic, manual fallback |
| Mac hardware failure | HIGH | Cloud backup, documented recovery |
| Storage costs exceed budget | LOW | DVC garbage collection, monitoring |
| Drift goes undetected | MEDIUM | Automated drift detection, weekly reports |

---

## Key Files to Create/Modify

### New Files (Phase 1)
- `scripts/data_pipeline/ingest_supabase.py`
- `scripts/data_pipeline/prepare_datasets.py`
- `scripts/data_pipeline/quality_gates.py`
- `scripts/training/train_detector_mlflow.py`
- `scripts/training/train_species_mlflow.py`
- `scripts/training/train_sex_mlflow.py`
- `scripts/validation/validate_model.py`
- `scripts/export/export_to_coreml.py` (enhanced version)
- `scripts/train_all_models.sh`
- `configs/detector_config.yaml`
- `configs/species_config.yaml`
- `configs/sex_config.yaml`

### Modified Files
- `train_fish_detector_v4.py` → refactor into new structure
- `export_fish_detector_coreml_v4.py` → enhance with validation
- `calibrate_pixels_per_inch.py` → integrate into monitoring

### iOS App (No Changes Required for Phase 1-2)
- Models continue to be deployed via manual App Store releases
- Existing CatchReportPicMemo structure already captures needed data
- UploadCatchPicMemo already syncs to Supabase

---

## Next Steps

1. **Review this plan** - Does the phased approach work for you?
2. **Clarify questions** - Any constraints or preferences?
3. **Set up Cloudflare R2** - Create bucket for data storage (~5 min)
4. **Begin Phase 1 Week 1** - DVC and MLflow installation
5. **Iterate** - Adjust plan based on learnings

---

## Timeline Summary

```
Month 1 (Phase 1): Foundation
  Week 1: Infrastructure (DVC, MLflow)
  Week 2: Data pipeline
  Week 3: Training integration
  Week 4: Validation & export
  ✅ Outcome: One-command end-to-end training

Month 2 (Phase 2): Automation
  Week 5: Orchestration (cron/GitHub Actions)
  Week 6: Model registry
  Week 7: Monitoring dashboard
  Week 8: Auto-calibration
  ✅ Outcome: Fully automated weekly retraining

Months 3-4 (Phase 3): Advanced Features
  Weeks 9-10: Hyperparameter tuning
  Weeks 11-12: Active learning
  Weeks 13-14: A/B testing
  Weeks 15-16: Cost optimization
  ✅ Outcome: Self-improving ML system

Ongoing: 15 min/week to review dashboard and approve releases
```

This plan takes you from 8+ hours/week of manual ML work to 15 minutes/week of oversight, while scaling from 276 images to 10,000+ images and continuously improving model accuracy.
