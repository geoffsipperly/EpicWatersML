# Epic Waters MLOps Architecture

## High-Level System Architecture

```mermaid
flowchart TB
    subgraph iOS["iOS App (EpicWaters)"]
        User[User Takes Photo]
        ML[ML Models Predict<br/>- Species<br/>- Sex<br/>- Length]
        Correct[User Reviews<br/>& Corrects]
        Memo[CatchReportPicMemo<br/>Initial + Final Values]

        User --> ML
        ML --> Correct
        Correct --> Memo
    end

    subgraph Cloud["Supabase Cloud Backend"]
        Upload[upload-catch-reports-v3<br/>Edge Function]
        DB[(catch_reports<br/>Table)]
        Storage[Photo Storage<br/>Base64]

        Memo --> Upload
        Upload --> DB
        Upload --> Storage
    end

    subgraph DataPipeline["Data Pipeline (Automated)"]
        Ingest[Ingest Script<br/>ingest_supabase.py]
        RoboFlow[Roboflow<br/>Manual Annotations]
        Prepare[Prepare Datasets<br/>prepare_datasets.py]
        Quality[Quality Gates<br/>quality_gates.py]

        DB --> Ingest
        Storage --> Ingest
        RoboFlow --> Prepare
        Ingest --> Prepare
        Prepare --> Quality
    end

    subgraph Versioning["Data Versioning (DVC)"]
        DVC[DVC Tracking<br/>.dvc files in Git]
        R2[(Cloudflare R2<br/>S3-Compatible Storage)]
        Datasets[Versioned Datasets<br/>v5, v6, v7...]

        Quality --> DVC
        DVC --> R2
        DVC --> Datasets
    end

    subgraph Training["Training Pipeline (MLflow)"]
        Trigger{Retrain<br/>Trigger?}
        YOLOTrain[Train YOLOv8<br/>Fish Detector<br/>MPS GPU]
        SpeciesTrain[Train ViT<br/>Species Classifier]
        SexTrain[Train ViT<br/>Sex Classifier]
        Experiment[MLflow<br/>Experiment Tracking]
        Registry[MLflow<br/>Model Registry]

        Datasets --> Trigger
        Trigger -->|100+ new samples<br/>OR 30+ days<br/>OR drift detected| YOLOTrain
        Trigger -->|100+ new samples<br/>OR 30+ days<br/>OR drift detected| SpeciesTrain
        Trigger -->|100+ new samples<br/>OR 30+ days<br/>OR drift detected| SexTrain

        YOLOTrain --> Experiment
        SpeciesTrain --> Experiment
        SexTrain --> Experiment
        Experiment --> Registry
    end

    subgraph Validation["Validation & Export"]
        Validate[Validation Suite<br/>validate_model.py]
        Perf[Performance Check<br/>mAP, Accuracy, MAE]
        Regress[Regression Tests<br/>Golden Dataset]
        Calib[Calibration Check<br/>pixelsPerInch]
        Speed[Inference Speed<br/>< 100ms target]
        Export[CoreML Export<br/>export_to_coreml.py]
        Release[Release Package<br/>YYYYMMDD/]

        Registry --> Validate
        Validate --> Perf
        Validate --> Regress
        Validate --> Calib
        Validate --> Speed
        Perf --> Export
        Regress --> Export
        Calib --> Export
        Speed --> Export
        Export --> Release
    end

    subgraph Deployment["Deployment (Manual)"]
        XCode[Copy to Xcode<br/>Project]
        Build[Build & Test<br/>on Device]
        AppStore[App Store<br/>Submission]
        Rollout[Staged Rollout<br/>10% → 50% → 100%]

        Release --> XCode
        XCode --> Build
        Build --> AppStore
        AppStore --> Rollout
    end

    subgraph Monitoring["Monitoring & Feedback"]
        Dashboard[Streamlit Dashboard<br/>Performance Metrics]
        Drift[Drift Detection<br/>detect_drift.py]
        AutoCal[Auto-Calibration<br/>auto_calibrate.py]
        Analysis[Correction Analysis<br/>analyze_corrections.py]
        Alerts[Alerts & Reports<br/>Email/Slack]

        DB --> Dashboard
        DB --> Drift
        DB --> AutoCal
        DB --> Analysis
        Drift --> Alerts
        AutoCal --> Alerts
        Analysis --> Alerts
        Alerts --> Trigger
    end

    Rollout -.->|New predictions| User

    style iOS fill:#e1f5ff
    style Cloud fill:#fff4e1
    style DataPipeline fill:#e8f5e9
    style Versioning fill:#f3e5f5
    style Training fill:#ffe0b2
    style Validation fill:#ffccbc
    style Deployment fill:#ffebee
    style Monitoring fill:#e0f2f1
```

## Detailed Data Flow

```mermaid
sequenceDiagram
    participant U as User (iOS App)
    participant S as Supabase
    participant I as Ingest Script
    participant D as DVC
    participant T as Training Pipeline
    participant M as MLflow
    participant V as Validation
    participant E as Export
    participant X as Xcode/App Store

    Note over U: User catches fish
    U->>U: ML predicts species/sex/length
    U->>U: User corrects if wrong
    U->>S: Upload CatchReportPicMemo<br/>(initial + corrected values)

    Note over I: Nightly cron job
    I->>S: Fetch new corrections
    S-->>I: JSON data + photos
    I->>I: Deduplicate & validate
    I->>D: Version dataset
    D->>D: Track with DVC
    D->>D: Push to Cloudflare R2

    Note over T: Weekly or triggered
    D->>T: Load versioned dataset
    T->>T: Train YOLOv8 detector
    T->>T: Train ViT species
    T->>T: Train ViT sex
    T->>M: Log experiments
    M->>M: Save to model registry

    M->>V: Validate candidate models
    V->>V: Performance benchmarks
    V->>V: Regression tests
    V->>V: Calibration check

    alt Validation Passed
        V->>E: Export to CoreML
        E->>E: Create .mlpackage files
        E->>E: Generate release package
        E->>X: Human: Copy to Xcode
        X->>X: Build & test
        X->>X: Submit to App Store
        X->>U: Users receive update
    else Validation Failed
        V->>T: Alert: Model rejected
    end

    U->>S: More corrections...
    Note over S,T: Continuous improvement loop
```

## Component Interaction Details

```mermaid
graph LR
    subgraph Local["Local Development (Mac)"]
        Git[Git Repository]
        Code[Python Scripts]
        MLF[MLflow Server<br/>localhost:5000]
        Dash[Streamlit Dashboard<br/>localhost:8501]
    end

    subgraph Remote["Cloud Storage"]
        R2[Cloudflare R2<br/>Data + Models]
        Supa[Supabase<br/>User Corrections]
        GH[GitHub<br/>Code + Metadata]
    end

    subgraph Automation["Orchestration"]
        Cron[Cron Jobs<br/>Weekly Training]
        GHA[GitHub Actions<br/>CI/CD]
        Trigger[Smart Triggers<br/>check_retrain_trigger.py]
    end

    Code --> MLF
    Code --> Dash
    Code --> Git
    Git --> GH

    Code -->|dvc push/pull| R2
    Code -->|fetch data| Supa

    Cron -->|execute| Code
    GHA -->|execute| Code
    Trigger -->|trigger| Cron

    Supa -->|daily check| Trigger

    style Local fill:#e3f2fd
    style Remote fill:#fff3e0
    style Automation fill:#f1f8e9
```

## Training Pipeline Detail

```mermaid
flowchart TD
    Start[Start Training Run]
    Config[Load Config YAML<br/>detector_config.yaml]
    Data[Load Dataset<br/>from DVC]
    MLStart[Start MLflow Run<br/>Log Parameters]

    Start --> Config
    Config --> Data
    Data --> MLStart

    subgraph Training["Model Training"]
        Init[Initialize Model<br/>YOLOv8n.pt]
        Train[Train on MPS GPU<br/>50 epochs, batch=16]
        Val[Validate on Val Set]
        Test[Test on Test Set]

        Init --> Train
        Train --> Val
        Val --> Test
    end

    MLStart --> Training

    subgraph Logging["MLflow Logging"]
        LogParam[Log Hyperparameters<br/>epochs, batch, lr]
        LogMetric[Log Metrics<br/>mAP50, Precision, Recall]
        LogArtifact[Log Artifacts<br/>best.pt, plots, config]

        LogParam --> LogMetric
        LogMetric --> LogArtifact
    end

    Training --> Logging

    Decision{Metrics > Threshold?}
    Logging --> Decision

    Decision -->|Yes<br/>mAP50 > 0.85| Register[Register Model<br/>MLflow Registry]
    Decision -->|No| Reject[Model Rejected<br/>Alert Sent]

    Register --> End[Training Complete]
    Reject --> End

    style Training fill:#bbdefb
    style Logging fill:#c8e6c9
```

## Monitoring & Feedback Loop

```mermaid
flowchart LR
    subgraph Production["Production (iOS)"]
        Pred[Model Predictions]
        UserCorr[User Corrections]
    end

    subgraph Metrics["Real-Time Metrics"]
        Acc[Accuracy Tracking<br/>Species, Sex]
        MAE[Length MAE<br/>Tracking]
        CorrRate[Correction Rate<br/>% of catches corrected]
    end

    subgraph Analysis["Automated Analysis"]
        Drift[Distribution Drift<br/>K-S Test]
        PerfDrop[Performance Drop<br/>Last 7d vs Baseline]
        CalibDrift[Calibration Drift<br/>pixelsPerInch check]
        Pattern[Error Patterns<br/>Confusion Matrix]
    end

    subgraph Actions["Automated Actions"]
        Alert[Send Alerts<br/>Slack/Email]
        TriggerTrain[Trigger Retraining]
        RecalRec[Calibration<br/>Recommendation]
        Report[Weekly Report<br/>PDF/Email]
    end

    Pred --> Metrics
    UserCorr --> Metrics

    Metrics --> Acc
    Metrics --> MAE
    Metrics --> CorrRate

    Acc --> Drift
    Acc --> PerfDrop
    MAE --> CalibDrift
    UserCorr --> Pattern

    Drift -->|Significant| Alert
    PerfDrop -->|> 5% drop| Alert
    CalibDrift -->|> 5% drift| RecalRec

    Alert --> TriggerTrain
    RecalRec --> Report
    Pattern --> Report

    TriggerTrain -.->|New training run| Production

    style Production fill:#ffebee
    style Metrics fill:#e8f5e9
    style Analysis fill:#fff3e0
    style Actions fill:#e1f5fe
```

## Technology Stack Mapping

```mermaid
graph TB
    subgraph Stack["Technology Stack"]
        subgraph Data["Data Layer"]
            DVC[DVC<br/>Version Control]
            R2[Cloudflare R2<br/>Storage Backend]
            Supa[Supabase<br/>User Data]
        end

        subgraph ML["ML Layer"]
            Ultra[Ultralytics YOLOv8<br/>Detection]
            HF[HuggingFace<br/>Transformers ViT]
            PyTorch[PyTorch<br/>Deep Learning]
            MPS[Apple MPS<br/>GPU Training]
        end

        subgraph Ops["MLOps Layer"]
            MLflow[MLflow<br/>Experiments + Registry]
            DVC2[DVC<br/>Data Pipelines]
            Bash[Bash Scripts<br/>Orchestration]
            Cron[Cron<br/>Scheduling]
        end

        subgraph Monitor["Monitoring Layer"]
            Stream[Streamlit<br/>Dashboard]
            Scipy[SciPy<br/>Statistical Tests]
            Plotly[Plotly<br/>Visualizations]
        end

        subgraph Deploy["Deployment Layer"]
            CoreML[CoreML<br/>iOS Runtime]
            Xcode[Xcode<br/>Build System]
            AppStore[App Store<br/>Distribution]
        end
    end

    Data --> ML
    ML --> Ops
    Ops --> Monitor
    ML --> Deploy

    style Data fill:#e8eaf6
    style ML fill:#f3e5f5
    style Ops fill:#e0f2f1
    style Monitor fill:#fff8e1
    style Deploy fill:#fce4ec
```

## Phase Rollout Timeline

```mermaid
gantt
    title MLOps Implementation Timeline
    dateFormat YYYY-MM-DD
    section Phase 1: Foundation
    DVC + MLflow Setup           :p1w1, 2024-01-01, 1w
    Data Pipeline                :p1w2, after p1w1, 1w
    Training Integration         :p1w3, after p1w2, 1w
    Validation & Export          :p1w4, after p1w3, 1w

    section Phase 2: Automation
    Orchestration                :p2w1, after p1w4, 1w
    Model Registry               :p2w2, after p2w1, 1w
    Monitoring Dashboard         :p2w3, after p2w2, 1w
    Auto-Calibration            :p2w4, after p2w3, 1w

    section Phase 3: Advanced
    Hyperparameter Tuning        :p3w1, after p2w4, 2w
    Active Learning              :p3w2, after p3w1, 2w
    A/B Testing Framework        :p3w3, after p3w2, 2w
    Cost Optimization            :p3w4, after p3w3, 2w
```

---

## Key Insights

### Automation Triggers
1. **Schedule-based**: Weekly (every Sunday 2 AM)
2. **Data-based**: 100+ new corrections accumulated
3. **Time-based**: 30+ days since last training
4. **Drift-based**: Statistical distribution shift detected
5. **Performance-based**: Accuracy drops >5%

### Data Flow Stages
1. **Collection**: iOS app → Supabase (real-time)
2. **Ingestion**: Supabase → Local raw data (daily)
3. **Preparation**: Raw → Processed datasets (weekly)
4. **Versioning**: DVC → Cloudflare R2 (weekly)
5. **Training**: Datasets → Models (weekly/triggered)
6. **Validation**: Models → Quality checks (post-training)
7. **Export**: Validated models → CoreML (post-validation)
8. **Deployment**: CoreML → App Store (manual, bi-weekly)

### Feedback Loops
- **Fast Loop**: User corrections → Supabase → Dashboard (minutes)
- **Medium Loop**: Accumulated corrections → Retraining trigger (days/weeks)
- **Slow Loop**: New model → App Store → Users → Corrections (weeks/months)

