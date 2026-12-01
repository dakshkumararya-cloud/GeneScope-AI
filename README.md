# GeneScope AI
## RNA-Seq Based Differential Gene Expression Analysis for Identification of Disease-Associated Genes

GeneScope AI is an academic bioinformatics and machine-learning research application designed to analyse RNA sequencing expression data, identify differentially expressed genes, explore biological pathways, and investigate the ability of machine-learning models to distinguish COVID-19 samples from healthy controls.

## Project Objectives

- Perform RNA-seq differential gene expression analysis.
- Identify potential disease-associated genes.
- Explore enriched Gene Ontology biological processes.
- Train and compare machine-learning classification models.
- Interpret model predictions using SHAP.
- Evaluate generalisation using an independent external dataset.
- Provide an interactive web dashboard for exploring results and generating experimental predictions.

## Datasets

| Dataset | Role | Samples |
|---|---|---:|
| GSE152641 | Primary analysis and model development | 86 |
| GSE196822 | Independent external validation | 43 |

Primary cohort:
- 62 COVID-19 samples
- 24 healthy samples

External validation cohort:
- 34 COVID-19 samples
- 9 healthy samples

The external validation analysis excludes the bacterial coinfection group.

## Methodology

### 1. RNA-seq analysis
- Expression data preprocessing
- Exploratory data analysis
- Library-size and expression assessment
- Principal component analysis

### 2. Differential gene expression
Differential expression was analysed using DESeq2.

Significance threshold:
- Adjusted p-value < 0.05

### 3. Functional enrichment
Gene Ontology enrichment analysis was used to investigate biological processes associated with upregulated and downregulated genes.

### 4. Machine learning
The following classifiers were evaluated:
- Logistic Regression
- Random Forest
- Support Vector Machine

Feature selection and scaling were incorporated into the machine-learning pipelines.

### 5. Model explainability
SHAP was used to investigate the contribution of gene-expression features to model predictions.

### 6. External validation
The trained model was evaluated using an independent cohort to investigate generalisation beyond the primary dataset.

## Machine-learning results

Repeated stratified five-fold cross-validation (10 repeats) produced the following Logistic Regression results:

| Metric | Result |
|---|---:|
| Accuracy | 96.05% |
| Balanced accuracy | 95.91% |
| Precision | 98.46% |
| Recall | 96.12% |
| F1-score | 97.18% |
| ROC-AUC | 99.48% |

These are internal cross-validation estimates, not independent clinical performance estimates.

## External validation

On the independent validation cohort, the model achieved:

| Metric | Result |
|---|---:|
| Accuracy | 27.91% |
| Balanced accuracy | 54.41% |
| Precision | 100.00% |
| Recall | 8.82% |
| ROC-AUC | 85.95% |
| Average precision | 95.66% |

The default classification threshold resulted in low sensitivity. The external results demonstrate a substantial generalisation gap and should be interpreted cautiously.

## Dashboard Features

GeneScope AI contains eight interactive sections:

1. Home
2. Dataset Explorer
3. Differential Expression
4. GO Enrichment
5. Machine Learning
6. SHAP Explainability
7. External Validation
8. Interactive Prediction

## Project Structure

```text
GeneScope_AI/
├── app/
│   └── app.py
├── data/
├── results/
├── figures/
├── models/
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Python 3.13 is the target deployment version.

Install dependencies:

```bash
pip install -r requirements.txt
```

Launch the dashboard from the project root:

```bash
streamlit run app/app.py
```

## Model Input Format

The interactive prediction page expects a raw, non-negative RNA-seq count matrix:

- Rows: gene identifiers
- Columns: samples
- First column: Gene_ID

The model uses CPM normalisation followed by log2(CPM + 1). Input identifiers and measurement conventions should be compatible with the training data. Predictions with missing model features may be unreliable.

## Limitations

- The primary cohort is relatively small.
- Whole-blood expression may reflect differences in blood-cell composition.
- Clinical and demographic confounding may influence expression patterns.
- External validation performance shows a substantial generalisation gap.
- The external cohort has a small healthy control group.
- Missing gene features and differences in expression quantification can affect predictions.
- SHAP feature importance does not establish biological causality.

## Intended Use

This project is an academic research prototype for bioinformatics education and exploratory analysis.

It is not a clinically validated diagnostic system and must not be used to diagnose, screen, or guide treatment of patients.

## Technologies

- R and Bioconductor
- DESeq2
- Python
- Pandas and NumPy
- Scikit-learn
- SHAP
- Streamlit
- Matplotlib and Seaborn

## Acknowledgements

The project uses publicly available Gene Expression Omnibus (GEO) datasets.

Dataset accessions: GSE152641 and GSE196822.
