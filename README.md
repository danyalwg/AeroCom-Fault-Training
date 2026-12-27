# AeroCom Dataset and AI Model Studio

[Setup](#install-and-run-from-github) · [Workflow](#end-to-end-workflow) · [Training](#how-each-model-is-trained) · [Verification](#verification) · [Runtime application](https://github.com/danyalwg/AeroCom-RT-Fault-Analysis)

## Start here

Use this desktop application to build a labeled dataset from authorized healthy speech, generate controlled faults and compare classifiers. For an existing recording that you want to inspect immediately, use the runtime application instead.

1. Install dependencies below. First run `python -m pytest -q` to check the installation without needing a real corpus.
2. Choose a small set of distinct source recordings. Keep copies of one utterance in the same source group to avoid measuring memorization.
3. Generate examples and inspect the metadata and plots before training. Confirm every requested class is represented and each split contains independent sources.
4. Generate fresh features for the current 109-measurement schema. Train the selected branches, then inspect per-class errors alongside the aggregate scores.
5. Save the full bundle together. The historical baseline here and the newer [runtime bundle](https://github.com/danyalwg/AeroCom-RT-Fault-Analysis/tree/main/data/models/latest) differ. Avoid mixing individual weights, mappings and thresholds.

Recordings, training runs and intermediate datasets are excluded. The historical metrics below describe earlier experiments. Reproducing them requires the original data and split, not just the code.

## Install and Run from GitHub

This repository is the dataset-engineering and model-training half of AeroCom. The instructions below are written for a new Windows 10 or Windows 11 PC with an NVIDIA GPU.

### 1. Install the system prerequisites

Open **Command Prompt as Administrator** and run:

```bat
winget install -e --id Git.Git
winget install -e --id Gyan.FFmpeg
winget install -e --id Microsoft.VCRedist.2015+.x64
```

Install Python 3.11 or 3.12 from [python.org](https://www.python.org/downloads/windows/) if Python is not already installed. During installation, enable **Add Python to PATH**.

Install or update the NVIDIA graphics driver, then verify that Windows can see the GPU:

```bat
nvidia-smi
```

The standalone CUDA Toolkit is not required. The Python requirements install a CUDA-enabled PyTorch build.

### 2. Clone the repository

Close and reopen Command Prompt after installing Git, then run:

```bat
cd /d "%USERPROFILE%\Desktop"
git clone https://github.com/danyalwg/AeroCom-Fault-Training.git
cd AeroCom-Fault-Training
```

### 3. Install the Python dependencies

```bat
python -m pip install --upgrade pip setuptools wheel
python -m pip install --no-cache-dir -r requirements.txt
```

The requirements list uses package names. Check the installed stack with `python -m pip check`. Select a compatible GPU build from [PyTorch](https://pytorch.org/get-started/locally/) if needed.

### 4. Verify PyTorch and the GPU

```bat
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

CNN training can run on CPU, but it is designed for CUDA. If `CUDA` is `False`, update the NVIDIA driver and reinstall from `requirements.txt`.

### 5. Start the application

```bat
python main.py
```

The portable launcher performs the same action from any copied location:

```bat
launch_dataset_ai_app.bat
```

### 6. Run the verification suite

```bat
python -m pytest -q
```

---

## What This Application Is

The **AeroCom Dataset and AI Model Studio** is a standalone PySide6 desktop application for building an auditable aeronautical radio-telephony fault classifier. It owns the entire offline workflow:

1. Select and audit arbitrary folders of source audio.
2. Standardize recordings into a common acoustic format.
3. Create controlled fault examples at three severity levels.
4. Generate STFT, Mel, and engineered numerical representations.
5. Train three complementary model branches.
6. Select checkpoints and ensemble weights using validation data.
7. Evaluate exactly once on an untouched source-isolated test split.
8. Export checkpoints, plots, logs, predictions, and a reproducibility workbook.
9. Publish one portable `data/models/latest` bundle for the runtime application.

It is intentionally independent from the [AeroCom RT Fault Analysis Console](https://github.com/danyalwg/AeroCom-RT-Fault-Analysis). Training dependencies, large intermediate datasets, and experiment controls remain here; runtime inference, playback, Fault Studio, and transcription remain in the other repository.

## Why the Project Is Split into Two Applications

The original concept could have been implemented as one large desktop program, but that would combine two very different workloads.

| Concern | Dataset and AI Studio | RT Analysis Console |
|---|---|---|
| Primary user | Model developer | Operator, reviewer, demonstrator |
| Main workload | Dataset generation and long training jobs | Fast inference and interpretation |
| Storage pattern | Large feature folders and checkpoints | Small portable model bundle and run reports |
| Hardware pressure | Sustained GPU and CPU use | Short GPU/CPU inference bursts |
| Failure isolation | Training can be stopped without affecting deployment | Runtime stays usable without training code |
| Dependency scope | pandas, SHAP, Excel generation, training utilities | Whisper, playback, and runtime visualization |

The separation makes each folder relocatable, easier to explain, and easier to test. The only formal interface between them is the portable model package.

## Project Objective

The engineering objective is not merely to maximize one accuracy number. It is to create a traceable system that answers four questions:

1. **What data did the model learn from?**
2. **Can derivatives of one source recording leak across data splits?**
3. **Why was a particular model or checkpoint selected?**
4. **Can every reported plot and metric be reproduced from saved tables?**

This is why the application stores source lineage, immutable sample identifiers, validation probabilities, test predictions, class reports, and training histories instead of saving only a final weight file.

## End-to-End Workflow

```mermaid
flowchart LR
    A["Source audio folder"] --> B["Dataset audit"]
    B --> C["8 kHz mono standardization"]
    C --> D["3 second healthy clips"]
    D --> E["Six controlled fault classes"]
    E --> F["STFT images"]
    E --> G["Mel images"]
    E --> H["109 engineered features"]
    F --> I["STFT CNN"]
    G --> J["Mel CNN"]
    H --> K["Feature classifier selection"]
    I --> L["Aligned validation probabilities"]
    J --> L
    K --> L
    L --> M["Validation-selected ensemble"]
    M --> N["Optional healthy/clipping gate"]
    N --> O["Untouched test evaluation"]
    O --> P["Plots, workbook, and portable bundle"]
```

### Stage 1: Source selection and audit

The source folder can contain WAV, FLAC, MP3, AIFF, or AIF audio. The audit recursively discovers supported files and reports:

- total files and readable files
- total and average duration
- minimum and maximum duration
- sample-rate distribution
- mono/stereo channel distribution
- file-extension distribution
- estimated number of standardized clips
- unreadable-file details
- compressed archive warnings

The audit does not alter the source folder. Its purpose is to establish whether preparation is worth starting and to expose obvious quality problems before hours of processing are spent.

### Stage 2: Common audio standard

Every readable recording is converted to the same model domain:

| Setting | Default | Reason |
|---|---:|---|
| Sample rate | 8,000 Hz | Matches narrowband speech and limits unnecessary compute |
| Channels | Mono | Radio telephony is analyzed as one communication channel |
| Clip duration | 3.0 seconds | Long enough for spectral and envelope evidence, short enough for dense training |
| Overlap | 0.0 seconds | Avoids creating near-duplicate adjacent examples by default |
| Peak normalization | 0.98 | Provides stable numerical scale without hard saturation |
| Minimum accepted audio | 0.5 seconds | Rejects fragments too short to contain useful evidence |

DC offset is removed, non-finite samples are handled, stereo channels are averaged, and polyphase resampling is used when the source rate differs from 8 kHz. Clips shorter than three seconds but longer than the minimum are zero-padded.

Dataset-size limits are **unlimited by default**. Optional limits remain available for debugging or short experiments.

### Stage 3: Fault generation

Each healthy clip is retained as the healthy class and transformed independently into six controlled fault families. The severity rotates through low, medium, and high so the model sees a range rather than one fixed distortion.

| Class | What is changed | Low | Medium | High |
|---|---|---|---|---|
| `noise` | Gaussian broadband noise | 25 dB SNR | 15 dB SNR | 8 dB SNR |
| `clipping` | Signal-adaptive hard saturation | 98.5th active-sample percentile | 95th percentile | 88th percentile |
| `frequency_drift` | Time-varying sample displacement | 1.5 ms maximum shift | 4 ms | 8 ms |
| `fading` | Slow envelope attenuation and dropouts | 0.56 depth, 4 dropouts | 0.72, 6 | 0.84, 9 |
| `band_limited` | Fourth-order radio-style bandpass | 120-3200 Hz | 220-2200 Hz | 300-1450 Hz |
| `hum_interference` | Tonal electrical interference | 50 Hz | 50 and 100 Hz | 50, 100, and 400 Hz |

The random seed defaults to 42, so the same source order and configuration produce repeatable perturbations. Every exported sample stores its class, severity, source file, source clip index, parameters, duration, and sample rate.

### Stage 4: Three feature views

The branches do not receive identical information. That disagreement is deliberate.

#### STFT representation

The STFT branch uses a linear-frequency log-power spectrogram. It preserves detailed frequency position and transient texture, making it useful for clipping harmonics, hum lines, abrupt events, and narrow spectral changes.

#### Mel representation

The Mel branch compresses frequency bins onto a perceptual scale. It emphasizes broad speech-band structure and relative energy patterns, making it complementary to the fine-grained STFT view.

#### Engineered feature representation

The feature branch receives 109 numerical measurements covering:

- amplitude statistics and quantiles
- clipping and near-peak behavior
- frame-level RMS and dropout behavior
- zero-crossing statistics
- spectral centroid, spread, rolloff, entropy, flatness, and flux
- energy ratios across narrow frequency bands
- low-to-mid and high-to-mid ratios
- hum energy and local prominence at relevant tones
- cepstral coefficients

The shared spectral defaults are:

| Setting | Value |
|---|---:|
| FFT size | 512 |
| Hop length | 128 samples |
| Window | Hamming |
| CNN image size | 224 x 224 |
| Mel bands | 96 |
| Mel range | 80-3800 Hz |

## The Seven Classes

| Class | Interpretation |
|---|---|
| `healthy` | Acceptably clean radio-telephony baseline |
| `noise` | Broadband hiss, static, or degraded signal-to-noise ratio |
| `clipping` | Saturation and waveform flattening caused by overdrive |
| `frequency_drift` | Time-varying tuning-like or spectral displacement |
| `fading` | Unstable level, slow attenuation, or short signal dropouts |
| `band_limited` | Excessive loss of low or high speech-band content |
| `hum_interference` | Narrow tonal mains or receiver interference |

Healthy is not treated as the absence of data. It is a fully represented class trained from standardized source clips.

## How Each Model Is Trained

### STFT CNN

The STFT model receives one-channel spectrogram images. The default `AeroComResNet` uses:

- a 5 x 5 stride-2 convolutional stem
- batch normalization and SiLU activation
- residual blocks at 32, 64, and 128 channels
- a 192-channel final stage
- adaptive global average pooling
- dropout and a 96-unit hidden classifier layer
- one output logit for each of the seven classes

It was chosen instead of an unnecessarily large image network because the input is a structured single-channel spectrogram, not a natural photograph. Residual connections improve gradient flow while the compact channel count keeps training and deployment practical.

### Mel CNN

The Mel branch uses the same selectable CNN architecture but learns from Mel spectrograms. It is trained separately and saves separate best and last checkpoints. Sharing the architectural family keeps model capacity comparable; changing the input representation is what creates useful diversity.

### Enhanced Feature Classifier

The third branch must also be trained. It is not a fixed DSP rule. The application extracts 109 measurements and fits supervised classifiers that map those measurements to the seven labels. The expanded schema includes saturation-plateau, waveform-derivative, local-dropout, and envelope-modulation measurements used by the independent per-fault classifier bank.

When **Auto** is selected, three candidates are compared:

| Candidate | Why it is included |
|---|---|
| Histogram Gradient Boosting | Learns nonlinear decision boundaries with regularized additive trees |
| Extra Trees | Uses highly randomized trees to reduce variance and expose robust feature interactions |
| Random Forest | Uses bootstrap-style tree diversity and is often strong on mixed acoustic statistics |

The candidates are not selected by accuracy alone. The validation selection score is:

```text
selection_score = 0.65 * macro_F1
                + 0.20 * balanced_accuracy
                + 0.15 * lowest_class_F1
```

This prevents a candidate from winning by performing well on easy classes while failing one difficult fault class. Constant features are removed, missing values are median-imputed, and class-balanced sample weights are used.

For tree models, a displayed **iteration** means the evaluated tree-count checkpoint, not a neural-network epoch. The GUI and plots intentionally use different terminology.

## Training Integrity

### Source-isolated splitting

The most important protection is grouping by original recording. All healthy and fault-derived samples from one source recording are assigned to exactly one split.

Default split:

| Split | Share | Purpose |
|---|---:|---|
| Training | 70% | Fit neural and classical model parameters |
| Validation | 15% | Select checkpoints, candidates, calibration, weights, and cascade retention |
| Test | 15% | Final reporting only |

The same immutable split map is used by all three branches. This makes branch probabilities alignable by sample ID and prevents the ensemble from comparing predictions produced from different test examples.

### CNN optimization

The defaults favor stable high-quality training:

| Parameter | Default |
|---|---:|
| Epochs | 200 |
| Batch size | 32 |
| Learning rate | 0.0003 |
| Optimizer | AdamW |
| Weight decay | 0.0001 |
| Early-stopping patience | 50 epochs |
| Minimum improvement | 0.0005 |
| Gradient clip norm | 1.0 |
| Scheduler | ReduceLROnPlateau |
| Scheduler patience | 10 epochs |
| Scheduler factor | 0.5 |
| Minimum learning rate | 0.000001 |
| Label smoothing | 0.05 |
| Augmentation probability | 0.35 |
| Time mask | 0.06 |
| Frequency mask | 0.05 |
| Mixed precision | Enabled when CUDA supports it |

Class-weighted loss addresses class imbalance. Validation macro F1 is the primary checkpoint monitor because raw accuracy can conceal a collapsed minority class. The last epoch is always saved separately from the best validation checkpoint.

### Early stopping and checkpoint selection

Early stopping is applied independently to the STFT and Mel CNN branches. One branch can stop while the other continues because each branch maintains its own best score and no-improvement counter.

For every completed CNN epoch, the trainer follows this sequence:

1. Train on the training split.
2. Evaluate the current weights on the validation split.
3. Compare validation macro F1 with the best value seen by that branch.
4. Save `best.pt` and reset the no-improvement counter when macro F1 improves by more than `min_delta`.
5. Also accept an F1 tie within `min_delta` when validation loss is lower; this gives equally balanced checkpoints a deterministic tie-breaker.
6. Otherwise increment the branch's no-improvement counter.
7. Stop only when the counter reaches the configured patience. With the default patience of 50, this means 50 consecutive non-improving epochs, not epoch 50.
8. Save `last.pt` from the final completed epoch whether training ended normally, reached the epoch limit, or stopped early.

The default `min_delta` is `0.0005`, equal to 0.05 percentage points of macro F1. Changes smaller than that are treated as a plateau unless the validation-loss tie-breaker applies. This prevents numerical noise from continually resetting patience.

The default ReduceLROnPlateau scheduler observes the same validation macro F1 but has a shorter patience of 10 epochs. It can therefore lower the learning rate several times while the 50-epoch early-stopping window still gives the branch time to improve at the new rate. The alternative cosine scheduler follows its predefined epoch schedule instead.

| CNN artifact | Meaning | Used for final evaluation and packaging |
|---|---|---|
| `best.pt` | Validation-selected checkpoint with the strongest macro F1, using lower validation loss to resolve near-ties | Yes |
| `last.pt` | Weights from the final completed epoch | No; retained for diagnostics, resuming experiments, and best-versus-last comparison |
| `training_metrics.csv` | Every completed epoch, current best epoch, and no-improvement count | Evidence for plots and audit |

The untouched test split is evaluated only after `best.pt` has already been selected. Test accuracy cannot influence early stopping or checkpoint selection.

### What counts as the best feature model

The enhanced feature branch has two nested choices: which classifier family wins and which evaluated iteration or tree count is best within that family.

- Histogram Gradient Boosting uses its own training-side early stopping, capped at 25 non-improving internal iterations by default. Every fitted stage is then scored on the shared external validation split.
- Random Forest and Extra Trees are evaluated at tree-count checkpoints of 25, 50, 100, 200, and the configured maximum, with duplicate checkpoints removed when the maximum is smaller.
- A feature checkpoint improves only when its composite selection score rises by more than `min_delta`.
- The best checkpoint within each candidate is retained. The winning classifier is the candidate with the highest composite score; validation macro F1 and lowest-class F1 break exact ties.
- The selected family is refitted at its winning iteration on the full training split, optionally sigmoid-calibrated on validation data, and saved as `best.joblib`. The selected family's final evaluated iteration is saved separately as `last.joblib`.

The feature branch uses the composite score shown earlier because the best feature model is the one with the strongest balanced class behavior, not necessarily the highest raw accuracy or the largest number of trees.

### What counts as the best final system

Model selection occurs in layers, and each layer uses validation evidence only:

| Selection layer | Candidate set | Decision rule |
|---|---|---|
| STFT branch | Completed STFT epochs | Highest validation macro F1; lower validation loss resolves near-ties |
| Mel branch | Completed Mel epochs | Highest validation macro F1; lower validation loss resolves near-ties |
| Feature branch | HGB, Extra Trees, Random Forest and their evaluated iterations | Highest composite balanced-performance score |
| Ensemble weights | Configured weights versus SLSQP-optimized weights | Minimize validation log loss while preserving macro F1 within 0.2 percentage points |
| Healthy/clipping cascade | Base ensemble versus specialist-corrected output | Retain only when validation focus macro F1 does not decline and accuracy falls by no more than 0.2 percentage points |
| Portable final bundle | Validation-selected branch checkpoints, selected weights, and an eligible cascade | Package the complete validation-selected inference system |

`target_accuracy` is not a stopping rule, checkpoint criterion, or mechanism for altering predictions. It is evaluated after final test reporting and produces the `target_accuracy_met` status. A run below 90% can still contain the correct best model for that run; it means the measured system did not reach the configured project target.

### Ensemble-weight selection

Each branch exports aligned validation probabilities. Starting weights match the deployed RT Analysis app bundle: 58% STFT, 34% Mel, and 8% enhanced feature classifier. SLSQP optimization minimizes validation log loss under these constraints:

- all weights are non-negative
- weights sum to one
- each branch retains at least 2% when three branches are present
- optimized weights must preserve configured macro F1 within 0.2 percentage points

For class `c`, the fused probability is:

```text
P(c) = w_stft * P_stft(c)
     + w_mel * P_mel(c)
     + w_features * P_features(c)
```

Probabilities are normalized before and after fusion.

### Healthy/clipping specialist

Healthy versus clipping has historically been the weakest boundary. The optional second stage is a balanced logistic-regression gate trained only from source-isolated validation outputs. It is retained only when an independent validation-selection subset shows improvement. Test results are reported both before and after the gate, so its benefit cannot be hidden.

## GUI Walkthrough

### Dataset

#### Source and Audit

Select any audio folder, inspect measured statistics, and decide whether to proceed. The page uses summary cards, distribution panels, and live progress rather than terminal-only output.

#### Preparation Pipeline

Run healthy preparation, fault generation, and feature generation as separate steps or as a complete sequence. Each stage reports current work, item counts, progress, results, and logs.

#### Processed Datasets

Select an already processed feature folder. Capability checks show whether STFT images, Mel images, numerical features, class coverage, and source-lineage metadata are present. This avoids repeating expensive preparation.

### Model Training

#### Configuration

Choose the processed dataset and configure training, optimization, robustness, data-split, feature-model, and ensemble settings. Information buttons explain each parameter. Full ensemble and individual branch actions are separate.

#### Live Progress

The live page shows the active branch, epoch or iteration, batch progress, training/validation metrics, learning rate, no-improvement count, ETA, candidate comparisons, checkpoint events, and finalization progress. Worker threads keep the GUI responsive.

#### Data Audit

Before training, the application checks sample count, class count, source-group count, split coverage, minimum samples per class, minimum source diversity, and cross-split leakage. Training is blocked when the integrity contract is violated.

### Reports

Reports summarize branch and ensemble test results, checkpoint locations, plot-package status, workbook status, target status, and output paths.

### Logs

Runtime messages are captured in the GUI and in the run log. Search and filtering make long preparation and training sessions easier to review.

## Results and How to Read Them

### Canonical run-028 evaluation

Run `028_2026-06-25_23-24-53_run` is the canonical measured seven-class evaluation. It contains 7,067 processed samples from 2,657 source recordings, with 4,947/1,060/1,060 source-grouped training, validation, and test samples and no source-group leakage.

| Model | Best step | Test accuracy | Test macro F1 |
|---|---:|---:|---:|
| STFT CNN | 153 | 94.34% | 94.33% |
| Mel CNN | 143 | 93.21% | 93.20% |
| Enhanced Feature Classifier | 172 | 92.92% | 92.93% |
| Fixed 58/34/8 weighted ensemble | Report-level fusion | 94.43% | 94.43% |

The fixed ensemble calculation uses the RT Analysis branch weights:

| Branch | Weight |
|---|---:|
| STFT CNN | 58.00% |
| Mel CNN | 34.00% |
| Enhanced Feature Classifier | 8.00% |

The weighted result was recomputed from the three aligned run-028 test prediction tables. The weights were fixed before this calculation and were not optimized against the test labels. The later cascaded package is a separate experimental state and is not the canonical result documented here.

### Independent per-fault classifier bank

The separately deployed one-vs-rest classifiers use validation-selected thresholds and an untouched source-grouped test split. Clipping and fading were regenerated with measurable severity definitions after the original fixed clipping threshold was found to produce effectively indistinguishable low-severity labels.

| Classifier | Test accuracy | Test F1 | ROC AUC | Average precision |
|---|---:|---:|---:|---:|
| Noise | 99.22% | 97.22% | 99.94% | 99.69% |
| Clipping | 99.57% | 98.47% | 99.99% | 99.96% |
| Frequency Drift | 99.19% | 97.11% | 99.92% | 99.46% |
| Fading | 98.79% | 95.79% | 99.88% | 99.36% |
| Band Limited | 99.51% | 98.26% | 99.97% | 99.72% |
| Hum Interference | 99.99% | 99.96% | 100.00% | 100.00% |

These binary results describe the controlled synthetic fault-discrimination task; they do not replace the lower measured seven-class CNN/ensemble results above and should not be presented as real-world prevalence performance.

## Plot and Workbook Package

The report generator defines up to 57 presentation plots when all source artifacts are available.

```text
plots/model_training_report/
|-- 01_Training/
|   |-- STFT_CNN/
|   |-- Mel_CNN/
|   `-- Enhanced_Feature_Classifier/
|-- 02_Test_Set/
|-- 03_Ensemble/
|-- 04_Probability_Reliability/
|-- 05_Dataset_Robustness/
`-- 06_Feature_Model/
```

### Training plots

- training and validation accuracy
- training and validation loss
- training and validation macro F1
- learning-rate schedule
- generalization gap
- best step versus stopped step

### Test plots

- normalized confusion matrix
- per-class precision, recall, and F1
- final metric summary
- class support
- top misclassification pairs

### Ensemble plots

- final ensemble confusion matrix
- individual branches versus ensemble
- ensemble per-class metrics
- branch-weight contribution
- agreement/disagreement matrix
- ablation study
- cascade before/after comparison

### Probability reliability plots

- calibration diagram
- correct versus incorrect confidence
- per-class precision-recall curves
- prediction entropy
- Brier score and expected calibration error

### Dataset robustness plots

- split class distribution
- severity performance
- source performance
- SNR performance
- duration performance
- dataset-size learning curve
- source leakage audit

### Feature-model plots

- permutation importance
- SHAP summary
- feature distributions by class
- feature correlation heatmap
- PCA projection

`reports/model_training_reproducibility.xlsx` stores histories, predictions, class metrics, split assignments, calibration bins, robustness tables, ensemble ablations, feature statistics, and a plot index. The goal is to make plots reconstructable from tabular evidence rather than trusting an image alone.

## Saved Checkpoints and Deployment

The tracked `data/models/latest` bundle is the original deployment snapshot from commit `e4adee5`. It predates the expanded 109-feature pipeline. Keep it with its original feature schema when reproducing earlier results.

For a new classifier bank, regenerate the features, then select **Hybrid Classifiers** in Model Training. The run saves its manifest under `models/hybrid_classifiers/` and its summary under `reports/hybrid_classifier_training_summary.json`. Training also publishes the bank locally under `data/models/latest/hybrid_classifiers/`. These generated classifiers are excluded from Git.

Every numbered run keeps branch-local best and last checkpoints where applicable. A completed accepted run publishes only the selected best members to:

```text
data/models/latest/
|-- ensemble_manifest.json
|-- label_mapping.json
|-- training_summary.json
|-- training_metrics.csv
|-- stft/best.pt
|-- mel/best.pt
|-- audio_features/best.joblib
`-- cascade/healthy_clipping_cascade.joblib
```

The package is replaced through a staging directory so an interrupted copy cannot leave a half-old, half-new ensemble. To deploy it, replace the entire `data/models/latest` folder in the RT Analysis repository.

## Run-Folder Policy

Run folders are numbered and timestamped. Startup creates only the run root, logging area, and metadata that immediately receives content. Other directories are created lazily immediately before an artifact is written.

All output paths are resolved and validated against the run root. Attempts to save through `..` or an absolute path outside the run are rejected.

## Command-Line Interface

The GUI is the primary workflow, but every core stage is also scriptable.

```bat
python main.py --analyze-dataset --source-dataset "C:\path\to\audio"
python main.py --prepare-dataset --source-dataset "C:\path\to\audio"
python main.py --generate-faults
python main.py --generate-features
python main.py --full-pipeline --source-dataset "C:\path\to\audio"
```

Train all branches from an existing processed dataset:

```bat
python main.py --train --features-dir "C:\path\to\features\spectrograms"
```

Train one branch:

```bat
python main.py --train-stft --features-dir "C:\path\to\features\spectrograms"
python main.py --train-mel --features-dir "C:\path\to\features\spectrograms"
python main.py --train-features --features-dir "C:\path\to\features\spectrograms"
```

Evaluate a saved package:

```bat
python main.py --evaluate --checkpoint "C:\path\to\ensemble_manifest.json" --features-dir "C:\path\to\features\spectrograms"
```

Run `python main.py --help` for optimizer, scheduler, augmentation, data-split, tree-model, calibration, limit, and ensemble-weight options.

## Repository Structure

```text
AeroCom-Fault-Training/
|-- main.py
|-- launch_dataset_ai_app.bat
|-- requirements.txt
|-- README.md
|-- data/
|   `-- models/latest/
|-- src/
|   |-- audio_processing.py
|   |-- config.py
|   |-- data_manager.py
|   |-- fault_injection.py
|   |-- features.py
|   |-- gui.py
|   |-- model.py
|   |-- model_plots.py
|   |-- run_manager.py
|   `-- training.py
|-- tests/
`-- runs/                 generated locally and ignored by Git
```

## Code Ownership

| File | Responsibility |
|---|---|
| `main.py` | CLI parsing, GUI orchestration, background jobs, processed-dataset selection |
| `src/gui.py` | PySide6 widgets, layouts, signals, live telemetry, report presentation |
| `src/config.py` | Immutable defaults, overrides, and validation rules |
| `src/data_manager.py` | File discovery, audio inspection, and source indexing |
| `src/audio_processing.py` | Loading, mono conversion, resampling, normalization, segmentation |
| `src/fault_injection.py` | Deterministic class-specific fault generation |
| `src/hybrid_classifiers.py` | Independent per-fault training, validation thresholds and classifier export |
| `src/features.py` | STFT, Mel, image conversion, and 109-feature extraction |
| `src/model.py` | CNN architectures and checkpoint serialization |
| `src/training.py` | Splits, audits, fitting, checkpointing, calibration, fusion, cascade, evaluation |
| `src/model_plots.py` | Plot suite and reproducibility workbook |
| `src/run_manager.py` | Numbered runs, lazy directories, safe output paths, JSON/CSV/text saving |
| `tests/` | Training integrity, GUI, run-folder, and reporting regressions |

The GUI does not implement model mathematics. It emits user intent and displays state; backend modules perform dataset, training, plotting, and persistence work.

## Verification

Run the complete suite:

```bat
python -m pytest -q
```

Useful focused checks:

```bat
python -m pytest tests/test_training_integrity.py -q
python -m pytest tests/test_model_report.py -q
python -m pytest tests/test_run_manager.py -q
python -m pytest tests/test_gui_regressions.py -q
```

For a headless GUI check:

```bat
set QT_QPA_PLATFORM=offscreen
python -m pytest tests/test_gui_regressions.py -q
```

## Troubleshooting

### CUDA is unavailable

```bat
python -c "import torch; print(torch.cuda.is_available()); print(torch.version.cuda)"
```

Update the NVIDIA driver. Then select matching torch and torchvision builds from [PyTorch](https://pytorch.org/get-started/locally/).

### Compressed audio cannot be decoded

Verify FFmpeg:

```bat
ffmpeg -version
```

Restart Command Prompt after installing FFmpeg.

### Training appears inactive before the first epoch

The GUI reports dataset auditing, split construction, data-loader preparation, batches, validation, checkpointing, feature-candidate fitting, and report generation. Large datasets may spend substantial time preparing the first cache or batch even when the epoch counter has not advanced.

### Out-of-memory during CNN training

Reduce batch size, disable mixed precision only for diagnosis, use gradient accumulation, or select the compact custom CNN. Do not reduce dataset integrity rules to solve a memory problem.

### Full ensemble is disabled

The selected processed dataset must contain aligned STFT images, Mel images, numerical features, all configured classes, and source-lineage metadata. Use an individual branch action when only one representation exists.

### Metrics look high but one class is weak

Inspect macro F1, lowest-class F1, normalized confusion matrices, per-class recall, and class support. Accuracy alone is insufficient for a seven-class project.

## Limitations

- Most fault examples are controlled transformations of source recordings; external real receiver faults may differ.
- A source-isolated split prevents direct recording leakage but does not prove cross-airport or cross-receiver generalization.
- The classifier is single-label at training time. True simultaneous multi-label training requires explicitly labeled multi-fault targets.
- Confidence requires calibration analysis; a softmax value is not automatically an empirical probability.

## Recommended Next Experiments

1. Collect independent real fault recordings from different receivers and locations.
2. Create a true multi-label dataset rather than inferring multiple faults after single-label training.
3. Run source-domain holdouts where entire airports, frequencies, or receiver types are excluded from training.
4. Compare compact CNNs with pretrained audio encoders under the same split contract.
5. Add temperature scaling or isotonic calibration selected on validation data.
6. Repeat final training under several seeds and report confidence intervals.
7. Export the accepted ensemble to ONNX only after checking numerical parity.

## Summary

The Dataset and AI Model Studio was designed as an evidence-producing training system rather than a one-button accuracy generator. Its central ideas are source-isolated evaluation, complementary feature branches, validation-only model selection, honest untouched test reporting, and complete artifact preservation. A reader should be able to follow the project from raw audio to a portable model bundle and understand why every major design decision exists.

## Reuse

[Source-available terms](LICENSE.md) permit reuse with attribution and restrict AI training on the original material. Third-party terms remain in effect.
