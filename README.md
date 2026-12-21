🦟 DanaScope

Detecting Dengue Mosquitoes by Their Wingbeats

DanaScope classifies mosquito species from short wingbeat recordings and flags Aedes, the dengue carrier. We compare four classical machine-learning models (Logistic Regression, Decision Tree, Random Forest and SVM) on the same features, the same data split and the same metrics.

AI Lab project · United International University · Team DanaScope

Table of contents
Problem
Our idea
Key features
Dataset
Methodology
Models
Evaluation metrics
Results and analysis
Project structure
Getting started
Team and branches
Git workflow
Timeline
References
Problem

Dengue is a serious and growing health problem in Bangladesh. 2023 was the worst year on record, with 321,179 people hospitalised and 1,705 deaths. By 25 November 2026, the year's death toll had already reached 526 (DGHS figures).

Dengue spreads through Aedes mosquitoes. Today, finding out which mosquitoes live in an area means catching them in traps and checking each one under a microscope. This is slow and needs trained experts.

Our idea

Every mosquito species beats its wings at its own speed, hundreds of times every second. This wingbeat pattern works like a fingerprint. DanaScope records a short wingbeat signal, turns it into numerical features, and uses a machine-learning model to answer two questions:

Task 1 — Species: which of 6 species is it?
Task 2 — Dengue alert: is it an Aedes mosquito or not?
Key features
Feature	What it means
4 models compared	Logistic Regression, Decision Tree, Random Forest and SVM, compared fairly
Dengue alert	A simple Aedes vs non-Aedes answer
Sensor → phone test	Train on sensor recordings, test on real smartphone recordings
Noise test	Fan and traffic noise added to clips to test robustness
Lightweight	Small models that could run inside a low-cost smart trap
Live demo	Run a recording on a laptop and see the predicted species and risk
Dataset

The audio files are not stored in this repository (about 4 GB). Each team member downloads them separately.

Wingbeats (main data: training and testing)
279,566 wingbeat recordings from 6 mosquito species
Mono, 8 kHz, 0.625 s per clip (5,000 samples), recorded with an optical sensor
Download: kaggle.com/datasets/potamitis/wingbeats (free Kaggle account)
Unzip into data/raw/wingbeats/

We use a balanced sample of 5,000 clips per species (30,000 clips in total).

Species	Dengue carrier
Aedes aegypti	✅ Yes
Aedes albopictus	✅ Yes
Anopheles arabiensis	No
Anopheles gambiae	No
Culex pipiens	No
Culex quinquefasciatus	No
Abuzz (real-world test only)
Mosquito recordings made with ordinary smartphones, in mixed formats (WAV, MP4, M4A, AMR)
We use only the 6 species that match Wingbeats (about 287 MB)
Download: datadryad.org (doi:10.5061/dryad.98d7s) (Dryad login needed)
Put the files in data/raw/abuzz/, then convert them to 8 kHz mono WAV with ffmpeg
Never used for training
Methodology
Load data — build a metadata table (file path, species, genus, Aedes yes/no, recording group) and sample 5,000 clips per species.
Preprocess — 8 kHz mono, same clip length, volume normalised; Abuzz clips cut into 0.625 s windows.
Extract features — one row per clip: main wingbeat frequency and harmonics, MFCC mean and std, spectral centroid, bandwidth, roll-off, zero-crossing rate and band energies. Saved to data/features/features.csv.
Split and scale — the same 80/20 train/test split for every model (fixed random seed, grouped by recording session to avoid data leakage). StandardScaler is fitted on the training data only.
Train 4 models — each tuned with 5-fold GridSearchCV on the training data only.
Evaluate — accuracy, precision, recall and F1 on the test set, for both tasks.
Analyse and demo — feature importance, error analysis, the smartphone test, the noise test and a live demo.
Models
Model	Role in this project
Logistic Regression	Simple baseline; its coefficients show which features push a clip towards Aedes
Decision Tree	Readable rules, such as "peak frequency below X Hz"
Random Forest	Many trees vote together; ranks the most useful features
SVM (RBF kernel)	Curved decision boundary for species that look alike

Fair comparison: every model gets the same features, the same split, the same 5-fold tuning and the same metrics. Training and prediction time are measured too.

Evaluation metrics
Metric	Question it answers
Accuracy	How many clips were labelled correctly overall?
Precision	When the model says "Aedes", how often is it right?
Recall	Out of all real Aedes clips, how many did the model catch?
F1-score	The balance of precision and recall (macro-F1 for the 6-species task)

Recall matters most for dengue: a false alarm is only annoying, but a missed Aedes is a missed dengue risk.

Results and analysis

To be filled in after the experiments.

Task 1 — Species (6 classes)
Model	Accuracy	Macro precision	Macro recall	Macro F1	Train time
Logistic Regression					
Decision Tree					
Random Forest					
SVM					
Task 2 — Dengue alert (Aedes vs non-Aedes)
Model	Accuracy	Precision	Recall	F1
Logistic Regression				
Decision Tree				
Random Forest				
SVM				
Planned analysis
Confusion matrices: which species get mixed up, and why
Feature importance: which features matter most (Logistic Regression coefficients, Decision Tree rules, Random Forest importance)
Sensor → phone test: how much each model's accuracy drops on Abuzz recordings
Noise test: which model holds up as fan and traffic noise increases
Speed: which model is practical for a low-cost trap
Project structure
DanaScope/
├── data/
│   ├── raw/
│   │   ├── wingbeats/        # Kaggle download (not in Git)
│   │   └── abuzz/            # Dryad download (not in Git)
│   ├── processed/            # converted Abuzz clips (not in Git)
│   ├── metadata/             # metadata_wingbeats.csv, metadata_abuzz.csv
│   └── features/             # features.csv
├── src/                      # shared code
│   ├── load_data.py
│   ├── preprocess.py
│   ├── features.py
│   ├── split.py
│   └── evaluate.py
├── models/                   # one file per model
│   ├── logistic_regression.py
│   ├── decision_tree.py
│   ├── random_forest.py
│   └── svm.py
├── notebooks/                # exploration and plots
├── results/
│   ├── metrics/              # metric tables (CSV)
│   ├── figures/              # confusion matrices, feature importance
│   └── saved_models/         # trained models (not in Git)
├── demo/
│   └── demo.py               # live laptop demo
├── docs/                     # proposal slides and report
├── requirements.txt
├── .gitignore
└── README.md
Getting started

Requirements: Python 3.11 or 3.12, Git, and ffmpeg (only needed for the Abuzz conversion).

bash
# 1. Clone the repository
git clone https://github.com/awadhehossain/DanaScope.git
cd DanaScope

# 2. Install the libraries
pip install -r requirements.txt

# 3. Download Wingbeats from Kaggle and unzip it into data/raw/wingbeats/

# 4. Run the pipeline in order
python src/load_data.py
python src/preprocess.py
python src/features.py

Each model file in models/ builds its model with the same function, build_model(), which returns (model, param_grid). The shared src/evaluate.py saves the metrics and the confusion matrix to results/.

Team and branches
Member	Student ID	Branch(es)	Responsibilities
Md. Awadhe Hossain	0112330487	logisticregression_0112330487	Logistic Regression; data pipeline (load, preprocess, features, split); live demo
Arup Saha	0112330757	decisiontree_0112330757, randomforest_0112330757	Decision Tree and Random Forest; feature importance analysis
Adiba Anam	0112430538	svm_0112430538	SVM; shared evaluation script; noise test; Abuzz smartphone test
Git workflow
Never push to main directly. All code reaches main through a Pull Request.
One branch per model, named modelname_studentID.
Work only in your own files. A shared file is changed only by its owner (see the table above).
Never commit audio files. data/raw/, data/processed/ and results/saved_models/ are in .gitignore.
Keep main up to date in your branch: git pull origin main
Do not delete model branches after merging. Each member's work stays visible.
Timeline
Weeks	Work
1–2	Download data, build metadata, preprocess, extract features
3–4	Train and tune all 4 models
5–6	Evaluate, smartphone test, noise test
7–8	Live demo, final README, final presentation
References
Wingbeats dataset — Kaggle: potamitis/wingbeats
Abuzz dataset — Dryad: doi:10.5061/dryad.98d7s
Dengue figures for 2023 (DGHS) — bdnews24
Dengue figures for 2026 (DGHS, 25 November 2026) — bdnews24
Potamitis I. and Rigakis I., "Large Aperture Optoelectronic Devices to Record and Time-Stamp Insects' Wingbeats," IEEE Sensors Journal, 16(15), 2016.