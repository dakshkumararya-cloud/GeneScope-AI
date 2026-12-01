
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

# -----------------------------------------
# PAGE CONFIGURATION
# -----------------------------------------

st.set_page_config(
    page_title="GeneScope AI",
    page_icon="🧬",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIGURES_DIR = os.path.join(BASE_DIR, "figures")
MODELS_DIR = os.path.join(BASE_DIR, "models")


# -----------------------------------------
# DATA LOADING
# -----------------------------------------

@st.cache_data
def load_csv(path):
    return pd.read_csv(path)

@st.cache_resource
def load_model(path):
    return joblib.load(path)


# -----------------------------------------
# SIDEBAR
# -----------------------------------------

st.sidebar.title("🧬 GeneScope AI")
st.sidebar.caption("AI-powered transcriptomic analysis")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Dataset Explorer",
        "Differential Expression",
        "GO Enrichment",
        "Machine Learning",
        "SHAP Explainability",
        "External Validation",
        "Interactive Prediction"
    ]
)

st.sidebar.divider()
st.sidebar.info(
    "Research prototype | COVID-19 transcriptomic analysis"
)


# -----------------------------------------
# HOME
# -----------------------------------------

if page == "Home":

    st.title("🧬 GeneScope AI")
    st.subheader("AI-powered analysis of gene expression in COVID-19")

    st.write(
        "GeneScope AI integrates bioinformatics, machine learning "
        "and explainable AI to investigate transcriptomic differences "
        "between COVID-19 patients and healthy controls."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Samples", "86")
    col2.metric("Genes", "20,460")
    col3.metric("COVID-19", "62")
    col4.metric("Healthy", "24")

    st.divider()

    st.subheader("Project Objectives")

    st.markdown("""
    - Explore whole-blood gene expression profiles.
    - Identify differentially expressed genes.
    - Investigate enriched biological processes.
    - Develop machine-learning classification models.
    - Interpret important genes using SHAP.
    - Evaluate generalization using an independent cohort.
    """)

    st.subheader("Research Dataset")
    st.write("Primary dataset: GSE152641")

    st.info(
        "This application is a research and educational prototype. "
        "It is not intended for clinical diagnosis or treatment decisions."
    )


# -----------------------------------------
# DATASET EXPLORER
# -----------------------------------------

elif page == "Dataset Explorer":

    st.title("🧬 Dataset Explorer")
    st.write("Explore sample metadata and whole-blood gene expression profiles.")

    metadata = load_csv(
        os.path.join(DATA_DIR, "sample_metadata.csv")
    )

    expression = load_csv(
        os.path.join(DATA_DIR, "expression_matrix.csv")
    )

    # Validate expected columns
    if "Gene_ID" not in expression.columns:
        st.error("Gene_ID column was not found in expression_matrix.csv.")
        st.stop()

    if not {"Sample_ID", "Disease"}.issubset(metadata.columns):
        st.error("Required Sample_ID or Disease metadata column is missing.")
        st.stop()

    expression = expression.copy()
    metadata = metadata.copy()

    expression["Gene_ID"] = expression["Gene_ID"].astype(str)

    sample_columns = [
        col for col in expression.columns
        if col != "Gene_ID" and col in metadata["Sample_ID"].astype(str).values
    ]

    metadata["Sample_ID"] = metadata["Sample_ID"].astype(str)

    # Summary metrics
    col1, col2, col3 = st.columns(3)

    col1.metric("Total samples", len(metadata))
    col2.metric("Total genes", expression["Gene_ID"].nunique())
    col3.metric("Disease groups", metadata["Disease"].nunique())

    st.divider()

    # Disease filter
    st.subheader("Filter Dataset")

    disease_options = sorted(metadata["Disease"].dropna().unique())

    selected_diseases = st.multiselect(
        "Select disease groups",
        options=disease_options,
        default=disease_options
    )

    filtered_metadata = metadata[
        metadata["Disease"].isin(selected_diseases)
    ].copy()

    filtered_samples = [
        sample for sample in sample_columns
        if sample in filtered_metadata["Sample_ID"].values
    ]

    if filtered_metadata.empty:
        st.warning("Select at least one disease group.")
        st.stop()

    col1, col2 = st.columns(2)

    col1.metric("Filtered samples", len(filtered_metadata))
    col2.metric("Selected disease groups", len(selected_diseases))

    # Disease distribution
    st.subheader("Disease Distribution")

    counts = filtered_metadata["Disease"].value_counts()

    fig, ax = plt.subplots(figsize=(8, 4))
    counts.plot(kind="bar", ax=ax)
    ax.set_ylabel("Number of samples")
    ax.set_xlabel("Disease group")
    ax.set_title("Sample Distribution")
    ax.tick_params(axis="x", rotation=0)
    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    # Sample metadata
    st.subheader("Sample Metadata")

    selected_sample = st.selectbox(
        "Inspect an individual sample",
        options=filtered_metadata["Sample_ID"].tolist()
    )

    sample_details = filtered_metadata[
        filtered_metadata["Sample_ID"] == selected_sample
    ]

    st.dataframe(sample_details, use_container_width=True)

    with st.expander("View all filtered sample metadata"):
        st.dataframe(filtered_metadata, use_container_width=True)

    st.divider()

    # Gene search and expression visualization
    st.subheader("Gene Expression Explorer")

    gene_ids = expression["Gene_ID"].dropna().unique().tolist()

    selected_gene = st.text_input(
        "Enter a Gene ID (Entrez ID)",
        value=gene_ids[0] if gene_ids else "",
        help="Enter an exact Gene_ID from the expression matrix."
    ).strip()

    if selected_gene:

        gene_row = expression[
            expression["Gene_ID"] == selected_gene
        ]

        if gene_row.empty:
            st.warning("Gene ID not found in the expression matrix.")

        else:
            gene_values = gene_row.iloc[0][sample_columns]
            gene_values = pd.to_numeric(
                gene_values, errors="coerce"
            )

            # Normalize selected gene using total library sizes
            count_matrix = expression[sample_columns].apply(
                pd.to_numeric, errors="coerce"
            )

            library_sizes = count_matrix.sum(axis=0)

            valid_samples = [
                s for s in filtered_samples
                if s in gene_values.index
                and library_sizes[s] > 0
            ]

            if valid_samples:

                selected_counts = gene_values[valid_samples]
                selected_libraries = library_sizes[valid_samples]

                log_cpm = np.log2(
                    (selected_counts / selected_libraries) * 1_000_000 + 1
                )

                gene_plot_data = pd.DataFrame({
                    "Sample_ID": valid_samples,
                    "Log2_CPM": log_cpm.values
                })

                gene_plot_data = gene_plot_data.merge(
                    filtered_metadata[["Sample_ID", "Disease"]],
                    on="Sample_ID",
                    how="inner"
                )

                st.caption(
                    f"Showing expression for Gene ID: {selected_gene}"
                )

                fig, ax = plt.subplots(figsize=(8, 4))

                groups = gene_plot_data["Disease"].unique()

                plot_values = [
                    gene_plot_data.loc[
                        gene_plot_data["Disease"] == group,
                        "Log2_CPM"
                    ].dropna().values
                    for group in groups
                ]

                ax.boxplot(
                    plot_values,
                    tick_labels=list(groups),
                    showmeans=True
                )

                ax.set_ylabel("Log2(CPM + 1)")
                ax.set_title(
                    f"Expression of Gene {selected_gene}"
                )

                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

                with st.expander("View individual sample expression values"):
                    st.dataframe(
                        gene_plot_data,
                        use_container_width=True
                    )

            else:
                st.warning(
                    "No matching expression samples were available."
                )

    st.divider()

    # Expression matrix preview
    st.subheader("Expression Matrix Preview")

    preview_samples = filtered_samples[:8]

    preview = expression[
        ["Gene_ID"] + preview_samples
    ].head(20)

    st.dataframe(preview, use_container_width=True)

    st.caption(
        "Expression visualization uses CPM normalization followed by "
        "log2(CPM + 1)."
    )


# -----------------------------------------
# DIFFERENTIAL EXPRESSION
# -----------------------------------------

elif page == "Differential Expression":

    st.title("🧬 Differential Gene Expression")
    st.write(
        "Explore genes that show different expression levels "
        "between COVID-19 patients and healthy controls."
    )

    deg = load_csv(
        os.path.join(RESULTS_DIR, "Annotated_DEG_results.csv")
    ).copy()

    # Check required DESeq2 columns
    required_columns = ["padj", "log2FoldChange"]

    missing_columns = [
        col for col in required_columns if col not in deg.columns
    ]

    if missing_columns:
        st.error(
            f"Required DESeq2 columns are missing: {missing_columns}"
        )
        st.stop()

    deg["padj"] = pd.to_numeric(deg["padj"], errors="coerce")
    deg["log2FoldChange"] = pd.to_numeric(
        deg["log2FoldChange"], errors="coerce"
    )

    # Identify gene annotation column
    gene_candidates = [
        "SYMBOL", "Gene_Symbol", "gene_symbol",
        "external_gene_name", "Gene_ID", "Gene_ID.x",
        "ENTREZID", "Gene_ID.y"
    ]

    gene_column = next(
        (col for col in gene_candidates if col in deg.columns),
        None
    )

    if gene_column is None:
        gene_column = deg.columns[0]

    valid_deg = deg.dropna(
        subset=["padj", "log2FoldChange"]
    ).copy()

    valid_deg = valid_deg[
        valid_deg["padj"] >= 0
    ].copy()

    # Summary metrics
    total_genes = len(deg)
    significant = valid_deg[valid_deg["padj"] < 0.05]

    col1, col2, col3 = st.columns(3)

    col1.metric("Genes analyzed", f"{total_genes:,}")
    col2.metric("Significant DEGs", f"{len(significant):,}")
    col3.metric(
        "Genes with valid statistics",
        f"{len(valid_deg):,}"
    )

    st.divider()

    # Interactive thresholds
    st.subheader("Analysis Thresholds")

    col1, col2 = st.columns(2)

    with col1:
        max_p = st.slider(
            "Adjusted p-value threshold",
            min_value=0.001,
            max_value=0.1,
            value=0.05,
            step=0.001
        )

    with col2:
        fold_change_cutoff = st.slider(
            "Absolute log2 fold-change threshold",
            min_value=0.0,
            max_value=3.0,
            value=1.0,
            step=0.1
        )

    # Classify genes
    valid_deg["Regulation"] = "Not significant"

    up_mask = (
        (valid_deg["padj"] < max_p) &
        (valid_deg["log2FoldChange"] >= fold_change_cutoff)
    )

    down_mask = (
        (valid_deg["padj"] < max_p) &
        (valid_deg["log2FoldChange"] <= -fold_change_cutoff)
    )

    valid_deg.loc[up_mask, "Regulation"] = "Upregulated"
    valid_deg.loc[down_mask, "Regulation"] = "Downregulated"

    up_count = int(up_mask.sum())
    down_count = int(down_mask.sum())
    non_sig_count = len(valid_deg) - up_count - down_count

    col1, col2, col3 = st.columns(3)

    col1.metric("Upregulated genes", f"{up_count:,}")
    col2.metric("Downregulated genes", f"{down_count:,}")
    col3.metric("Not significant", f"{non_sig_count:,}")

    st.divider()

    # Volcano plot
    st.subheader("Volcano Plot")

    volcano_df = valid_deg.copy()

    volcano_df["minus_log10_padj"] = -np.log10(
        volcano_df["padj"].clip(lower=1e-300)
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    plot_colors = {
        "Not significant": "lightgrey",
        "Upregulated": "red",
        "Downregulated": "royalblue"
    }

    for category in [
        "Not significant", "Upregulated", "Downregulated"
    ]:
        subset = volcano_df[
            volcano_df["Regulation"] == category
        ]

        ax.scatter(
            subset["log2FoldChange"],
            subset["minus_log10_padj"],
            c=plot_colors[category],
            label=f"{category} ({len(subset)})",
            alpha=0.65,
            s=16
        )

    ax.axhline(
        -np.log10(max_p),
        linestyle="--",
        color="black",
        linewidth=1
    )

    ax.axvline(
        fold_change_cutoff,
        linestyle="--",
        color="black",
        linewidth=1
    )

    ax.axvline(
        -fold_change_cutoff,
        linestyle="--",
        color="black",
        linewidth=1
    )

    ax.set_xlabel("Log2 Fold Change (COVID-19 vs Healthy)")
    ax.set_ylabel("-Log10 Adjusted P-value")
    ax.set_title("Differential Gene Expression Volcano Plot")
    ax.legend()
    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "Red = upregulated; blue = downregulated; grey = not significant. "
        "Dashed lines indicate the selected thresholds."
    )

    st.divider()

    # Searchable gene table
    st.subheader("Explore Differentially Expressed Genes")

    col1, col2 = st.columns(2)

    with col1:
        direction = st.selectbox(
            "Filter by regulation",
            [
                "All",
                "Upregulated",
                "Downregulated",
                "Not significant"
            ]
        )

    with col2:
        gene_search = st.text_input(
            "Search gene symbol or ID",
            placeholder="Example: IFI27 or 3429"
        ).strip()

    filtered = valid_deg[
        valid_deg["padj"] < max_p
    ].copy()

    filtered = filtered[
        filtered["Regulation"] != "Not significant"
    ] if direction in ["Upregulated", "Downregulated"] else filtered

    if direction == "Not significant":
        filtered = valid_deg[
            valid_deg["Regulation"] == "Not significant"
        ].copy()

    elif direction in ["Upregulated", "Downregulated"]:
        filtered = filtered[
            filtered["Regulation"] == direction
        ].copy()

    if gene_search:
        filtered = filtered[
            filtered[gene_column].astype(str).str.contains(
                gene_search,
                case=False,
                na=False,
                regex=False
            )
        ]

    filtered = filtered.sort_values("padj")

    st.write(f"Displaying **{len(filtered):,} genes**")

    st.dataframe(
        filtered,
        use_container_width=True,
        height=450
    )

    st.download_button(
        "Download filtered DEG results",
        filtered.to_csv(index=False),
        "GeneScope_AI_Filtered_DEG_results.csv",
        "text/csv"
    )

    # Individual gene inspection
    st.subheader("Individual Gene Inspection")

    if not filtered.empty:

        gene_options = filtered[gene_column].dropna().astype(str).unique()

        if len(gene_options) > 0:

            selected_gene = st.selectbox(
                "Select a gene",
                gene_options
            )

            gene_details = filtered[
                filtered[gene_column].astype(str) == selected_gene
            ]

            st.dataframe(
                gene_details,
                use_container_width=True
            )

    else:
        st.info(
            "No genes match the current filters. "
            "Try adjusting the thresholds or search term."
        )


# -----------------------------------------
# GO ENRICHMENT
# -----------------------------------------


elif page == "GO Enrichment":

    st.title("🧬 Gene Ontology Enrichment Explorer")

    analysis_choice = st.radio(
        "Select enrichment analysis",
        ["Combined", "Upregulated", "Downregulated"],
        horizontal=True
    )

    go_files = {
        "Combined": "GO_Enrichment_Results.csv",
        "Upregulated": "GO_Upregulated_Results.csv",
        "Downregulated": "GO_Downregulated_Results.csv"
    }

    go = load_csv(
        os.path.join(RESULTS_DIR, go_files[analysis_choice])
    ).copy()

    required = ["ID", "Description", "GeneRatio", "FoldEnrichment",
                "p.adjust", "Count", "geneID"]

    missing = [c for c in required if c not in go.columns]

    if missing:
        st.error(f"Missing columns: {missing}")
        st.stop()

    for c in ["p.adjust", "FoldEnrichment", "Count", "RichFactor"]:
        if c in go.columns:
            go[c] = pd.to_numeric(go[c], errors="coerce")

    ratio = go["GeneRatio"].astype(str).str.split("/", expand=True)

    go["GeneRatio_numeric"] = (
        pd.to_numeric(ratio[0], errors="coerce") /
        pd.to_numeric(ratio[1], errors="coerce").replace(0, np.nan)
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("GO terms", len(go))
    c2.metric("Significant terms", int((go["p.adjust"] < 0.05).sum()))
    c3.metric("Maximum gene count", int(go["Count"].max()))

    st.subheader("Filter Biological Processes")

    max_p = st.slider(
        "Adjusted p-value threshold",
        0.001, 0.1, 0.05, 0.001,
        key="go_adjusted_p"
    )

    top_n = st.slider(
        "Number of processes to visualize",
        5, 30, 15
    )

    search = st.text_input(
        "Search GO ID or biological process"
    ).strip()

    filtered = go[
        go["p.adjust"].notna() &
        (go["p.adjust"] < max_p)
    ].copy()

    if search:
        mask = (
            filtered["ID"].astype(str).str.contains(
                search, case=False, regex=False
            ) |
            filtered["Description"].astype(str).str.contains(
                search, case=False, regex=False
            )
        )
        filtered = filtered[mask]

    filtered = filtered.sort_values("p.adjust")

    st.write(f"Matching biological processes: {len(filtered)}")

    if not filtered.empty:

        st.subheader("Top Enriched Biological Processes")

        plot_data = filtered.head(top_n).copy()
        plot_data["minus_log10"] = -np.log10(
            plot_data["p.adjust"].clip(lower=1e-300)
        )

        plot_data = plot_data.sort_values("minus_log10")

        fig, ax = plt.subplots(figsize=(10, 7))
        ax.barh(
            plot_data["Description"],
            plot_data["minus_log10"]
        )
        ax.set_xlabel("-Log10 Adjusted P-value")
        ax.set_title("Enriched Biological Processes")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("GeneRatio vs Fold Enrichment")

        scatter_data = filtered.dropna(
            subset=["GeneRatio_numeric", "FoldEnrichment"]
        )

        fig, ax = plt.subplots(figsize=(9, 5))

        scatter = ax.scatter(
            scatter_data["GeneRatio_numeric"],
            scatter_data["FoldEnrichment"],
            s=scatter_data["Count"].clip(lower=1) * 3,
            c=-np.log10(
                scatter_data["p.adjust"].clip(lower=1e-300)
            ),
            alpha=0.7
        )

        ax.set_xlabel("GeneRatio")
        ax.set_ylabel("Fold Enrichment")
        ax.set_title("GO Enrichment Strength")
        fig.colorbar(scatter, ax=ax, label="-Log10 Adjusted P-value")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Enrichment Results")

        columns = [
            c for c in [
                "ID", "Description", "GeneRatio",
                "FoldEnrichment", "RichFactor",
                "pvalue", "p.adjust", "qvalue",
                "Count", "geneID"
            ] if c in filtered.columns
        ]

        st.dataframe(
            filtered[columns],
            use_container_width=True,
            height=450
        )

        st.download_button(
            "Download filtered GO results",
            filtered.to_csv(index=False),
            "GeneScope_AI_GO_Results.csv",
            "text/csv"
        )

        st.subheader("Individual Biological Process Inspection")

        options = (
            filtered["ID"].astype(str) +
            " | " +
            filtered["Description"].astype(str)
        ).tolist()

        selected = st.selectbox("Select a GO term", options)
        selected_id = selected.split(" | ", 1)[0]

        details = filtered[
            filtered["ID"].astype(str) == selected_id
        ].iloc[0]

        st.write("**Biological process:**", details["Description"])
        st.write("**GO ID:**", details["ID"])
        st.write("**Genes:**", details["geneID"])
        st.write("**Gene count:**", int(details["Count"]))
        st.write("**Adjusted p-value:**", f"{details['p.adjust']:.3e}")

    else:
        st.info("No GO terms match these filters.")

    st.info(
        "GO enrichment identifies over-represented annotations. "
        "It does not independently prove biological activation or suppression."
    )

    if analysis_choice == "Upregulated":
        st.warning(
            "Interpret sensory and olfactory annotations cautiously. "
            "They do not establish a clinical smell-loss mechanism."
        )



# -----------------------------------------
# MACHINE LEARNING
# -----------------------------------------


elif page == "Machine Learning":

    st.title("Machine Learning Performance")
    st.markdown(
        "Evaluation of machine learning models for distinguishing "
        "COVID-19 samples from healthy controls."
    )

    st.info(
        "These results represent internal cross-validation on the "
        "GSE152641 primary dataset. External validation is reported "
        "separately on the External Validation page."
    )

    results = pd.DataFrame({
        "Model": [
            "Logistic Regression",
            "Random Forest",
            "SVM"
        ],
        "Accuracy": [0.9529, 0.9418, 0.9412],
        "Balanced Accuracy": [0.9506, 0.9183, 0.9423],
        "Precision": [0.9846, 0.9548, 0.9846],
        "Recall": [0.9513, 0.9667, 0.9346],
        "F1 Score": [0.9672, 0.9598, 0.9577],
        "ROC-AUC": [0.9962, 0.9928, 0.9962]
    })

    st.subheader("1. Model Performance Comparison")

    best_model = "Logistic Regression"

    c1, c2, c3 = st.columns(3)
    c1.metric("Best overall model", best_model)
    c2.metric("Best ROC-AUC", "99.62%")
    c3.metric("Best balanced accuracy", "95.06%")

    st.dataframe(
        results.style.format({
            "Accuracy": "{:.2%}",
            "Balanced Accuracy": "{:.2%}",
            "Precision": "{:.2%}",
            "Recall": "{:.2%}",
            "F1 Score": "{:.2%}",
            "ROC-AUC": "{:.2%}"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download model comparison CSV",
        data=results.to_csv(index=False).encode("utf-8"),
        file_name="GeneScope_AI_Model_Comparison.csv",
        mime="text/csv"
    )

    st.subheader("2. Visual Model Comparison")

    selected_metrics = st.multiselect(
        "Select performance metrics",
        [
            "Accuracy",
            "Balanced Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "ROC-AUC"
        ],
        default=["Accuracy", "F1 Score", "ROC-AUC"],
        key="ml_comparison_metrics"
    )

    if selected_metrics:
        chart_data = results.set_index("Model")[selected_metrics]
        st.bar_chart(chart_data, y_label="Score")
    else:
        st.warning("Select at least one metric to display the chart.")

    st.caption(
        "All values are proportions between 0 and 1. "
        "Higher values indicate better performance."
    )

    st.divider()

    st.subheader("3. Repeated Cross-Validation")

    st.markdown(
        "Logistic Regression was evaluated using repeated 5-fold "
        "cross-validation over 10 repetitions."
    )

    repeated = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "Balanced Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "ROC-AUC"
        ],
        "Mean": [
            0.9605,
            0.9591,
            0.9846,
            0.9612,
            0.9718,
            0.9948
        ],
        "Standard Deviation": [
            0.0455,
            0.0523,
            0.0309,
            0.0517,
            0.0326,
            0.0105
        ]
    })

    st.dataframe(
        repeated.style.format({
            "Mean": "{:.4f}",
            "Standard Deviation": "{:.4f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "The standard deviation describes variation across repeated "
        "cross-validation estimates. These folds are not independent "
        "external validation cohorts."
    )

    st.divider()

    st.subheader("4. Out-of-Fold Confusion Matrix")

    st.markdown(
        "The following matrix summarizes out-of-fold predictions "
        "from the primary dataset."
    )

    cm = [[23, 1], [3, 59]]

    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(figsize=(6, 4))
    image = ax.imshow(cm, interpolation="nearest")

    ax.set_title("Logistic Regression - Out-of-Fold Confusion Matrix")
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Healthy", "COVID-19"])
    ax.set_yticklabels(["Healthy", "COVID-19"])

    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, str(cm[i][j]),
                ha="center",
                va="center",
                color="black",
                fontsize=13
            )

    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown(
        """
        **Interpretation**
        - True negatives: 23 healthy samples correctly identified.
        - False positives: 1 healthy sample classified as COVID-19.
        - False negatives: 3 COVID-19 samples classified as healthy.
        - True positives: 59 COVID-19 samples correctly identified.
        """
    )

    st.metric("Out-of-fold accuracy", "95.35%")

    st.divider()

    st.subheader("5. Internal ROC Curve")

    roc_path = os.path.join(
        FIGURES_DIR,
        "GeneScope_AI_ROC_Curve.png"
    )

    if os.path.exists(roc_path):
        st.image(
            roc_path,
            caption="Internal ROC curve for Logistic Regression",
            use_container_width=True
        )
        st.metric("Out-of-fold ROC-AUC", "99.46%")
    else:
        st.warning(
            "ROC curve image was not found. "
            "Expected file: GeneScope_AI_ROC_Curve.png"
        )

    st.divider()

    st.subheader("6. Understanding the Evaluation Metrics")

    with st.expander("Accuracy"):
        st.write(
            "The proportion of all predictions that were correct."
        )

    with st.expander("Balanced Accuracy"):
        st.write(
            "The average of sensitivity and specificity. "
            "Useful when class sizes are unequal."
        )

    with st.expander("Precision"):
        st.write(
            "Among samples predicted as COVID-19, the proportion "
            "that were actually COVID-19."
        )

    with st.expander("Recall (Sensitivity)"):
        st.write(
            "Among actual COVID-19 samples, the proportion "
            "correctly identified by the model."
        )

    with st.expander("F1 Score"):
        st.write(
            "The harmonic mean of precision and recall."
        )

    with st.expander("ROC-AUC"):
        st.write(
            "Measures how well the model separates positive and "
            "negative samples across classification thresholds. "
            "It is not the same as accuracy."
        )

    st.warning(
        "Research prototype only: these internal results do not "
        "establish clinical diagnostic performance. The independent "
        "GSE196822 evaluation is presented separately."
    )




elif page == "SHAP Explainability":

    st.title("SHAP Explainability")

    st.markdown(
        "Understanding which gene-expression features contribute "
        "most strongly to the Logistic Regression model."
    )

    st.info(
        "SHAP importance describes model contribution magnitude. "
        "It does not establish biological causation or clinical relevance."
    )

    shap_path = os.path.join(
        FIGURES_DIR, "GeneScope_AI_Top20_SHAP.png"
    )

    shap_results = load_csv(
        os.path.join(
            RESULTS_DIR,
            "GeneScope_AI_Top20_Combined_Results.csv"
        )
    )

    if shap_results is None or shap_results.empty:
        st.error("SHAP results could not be loaded.")
    else:

        required_columns = [
            "Gene_ID",
            "Mean_Absolute_SHAP",
            "Mean_Signed_SHAP",
            "Gene_Symbol",
            "Gene_Description",
            "log2FoldChange",
            "padj"
        ]

        missing_columns = [
            col for col in required_columns
            if col not in shap_results.columns
        ]

        if missing_columns:
            st.error(
                "Required SHAP columns are missing: "
                + ", ".join(missing_columns)
            )
        else:

            shap_results = shap_results.copy()

            for col in [
                "Mean_Absolute_SHAP",
                "Mean_Signed_SHAP",
                "log2FoldChange",
                "padj"
            ]:
                shap_results[col] = pd.to_numeric(
                    shap_results[col], errors="coerce"
                )

            shap_results = shap_results.dropna(
                subset=["Mean_Absolute_SHAP"]
            )

            shap_results = shap_results.sort_values(
                "Mean_Absolute_SHAP",
                ascending=False
            )

            st.subheader("1. SHAP Summary Plot")

            if os.path.exists(shap_path):
                st.image(
                    shap_path,
                    caption="Top 20 genes ranked by SHAP importance",
                    use_container_width=True
                )
            else:
                st.warning("Original SHAP figure was not found.")

            st.divider()

            st.subheader("2. Global Gene Importance")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Genes analysed",
                str(len(shap_results))
            )

            col2.metric(
                "Top gene",
                str(shap_results.iloc[0]["Gene_Symbol"])
            )

            col3.metric(
                "Top mean absolute SHAP",
                f'{shap_results.iloc[0]["Mean_Absolute_SHAP"]:.4f}'
            )

            top_n = st.slider(
                "Number of top genes to display",
                min_value=5,
                max_value=len(shap_results),
                value=min(10, len(shap_results)),
                key="shap_top_n"
            )

            top_genes = shap_results.head(top_n).copy()

            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(9, 6))

            plot_data = top_genes.sort_values(
                "Mean_Absolute_SHAP",
                ascending=True
            )

            ax.barh(
                plot_data["Gene_Symbol"].astype(str),
                plot_data["Mean_Absolute_SHAP"]
            )

            ax.set_xlabel("Mean Absolute SHAP Value")
            ax.set_ylabel("Gene")
            ax.set_title("Global Gene Importance")
            fig.tight_layout()

            st.pyplot(fig)
            plt.close(fig)

            st.caption(
                "Higher mean absolute SHAP values indicate greater "
                "average contribution magnitude to model predictions."
            )

            st.divider()

            st.subheader("3. Individual Gene Inspection")

            gene_options = shap_results["Gene_Symbol"].fillna(
                shap_results["Gene_ID"].astype(str)
            ).astype(str).tolist()

            selected_gene = st.selectbox(
                "Select a gene",
                gene_options,
                key="shap_gene_selector"
            )

            selected_row = shap_results[
                shap_results["Gene_Symbol"].fillna(
                    shap_results["Gene_ID"].astype(str)
                ).astype(str) == selected_gene
            ].iloc[0]

            a, b, c = st.columns(3)

            a.metric(
                "Mean Absolute SHAP",
                f'{selected_row["Mean_Absolute_SHAP"]:.6f}'
            )

            b.metric(
                "log2 Fold Change",
                f'{selected_row["log2FoldChange"]:.4f}'
            )

            c.metric(
                "Adjusted p-value",
                f'{selected_row["padj"]:.3e}'
            )

            st.write(
                "**Gene ID:**",
                str(selected_row["Gene_ID"])
            )

            st.write(
                "**Gene description:**",
                str(selected_row["Gene_Description"])
            )

            st.write(
                "**Mean signed SHAP:**",
                f'{selected_row["Mean_Signed_SHAP"]:.3e}'
            )

            st.divider()

            st.subheader("4. SHAP Importance vs Differential Expression")

            st.markdown(
                "This plot compares model importance with the "
                "differential-expression log2 fold change."
            )

            fig, ax = plt.subplots(figsize=(9, 5))

            ax.scatter(
                shap_results["log2FoldChange"],
                shap_results["Mean_Absolute_SHAP"]
            )

            for _, row in shap_results.iterrows():
                ax.annotate(
                    str(row["Gene_Symbol"]),
                    (
                        row["log2FoldChange"],
                        row["Mean_Absolute_SHAP"]
                    ),
                    fontsize=8
                )

            ax.axvline(0, linestyle="--", linewidth=1)
            ax.set_xlabel("Differential Expression log2 Fold Change")
            ax.set_ylabel("Mean Absolute SHAP")
            ax.set_title(
                "Gene Expression Change vs Model Importance"
            )

            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            st.caption(
                "Positive log2 fold change indicates higher expression "
                "in the COVID group in the differential-expression "
                "analysis. SHAP importance is a separate model-based "
                "measurement."
            )

            st.divider()

            st.subheader("5. Complete SHAP Results Table")

            st.dataframe(
                shap_results,
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "Download complete SHAP results",
                data=shap_results.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="GeneScope_AI_SHAP_Results.csv",
                mime="text/csv"
            )

            st.divider()

            st.subheader("6. Scientific Interpretation")

            st.markdown(
                """
                - **Mean Absolute SHAP:** Measures the average magnitude
                  of a gene's contribution to model predictions.
                - **Mean Signed SHAP:** Represents the average signed
                  contribution. Values close to zero can result from
                  positive and negative contributions cancelling out.
                - **log2 Fold Change:** Represents the direction and
                  magnitude of differential gene expression.
                - **Adjusted p-value:** Indicates statistical evidence
                  after multiple-testing correction.

                SHAP importance does not prove that a gene causes
                COVID-19 or that it is a clinically validated biomarker.
                """
            )

            st.warning(
                "This page displays global gene-level SHAP summaries. "
                "Individual-sample SHAP explanations require the "
                "corresponding sample-level SHAP values."
            )




elif page == "External Validation":

    st.title("Independent External Validation")

    st.markdown(
        "Evaluation of the GeneScope AI model on the independent "
        "GSE196822 whole-blood RNA-seq cohort."
    )

    st.warning(
        "This is an independent research evaluation, not clinical "
        "validation. The external cohort contains only 9 healthy "
        "controls and 34 COVID-19 samples."
    )

    st.subheader("1. External Cohort Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total samples", "43")
    col2.metric("COVID-19", "34")
    col3.metric("Healthy", "9")
    col4.metric("Shared model features", "489 / 500")

    cohort_data = pd.DataFrame({
        "Group": ["COVID-19", "Healthy"],
        "Samples": [34, 9]
    })

    st.bar_chart(
        cohort_data.set_index("Group"),
        y="Samples"
    )

    st.caption(
        "The external evaluation excluded the 6 bacterial "
        "coinfection samples."
    )

    st.divider()

    st.subheader("2. External Model Performance")

    metric1, metric2, metric3 = st.columns(3)

    metric1.metric("ROC-AUC", "0.8595")
    metric2.metric("Average Precision", "0.9566")
    metric3.metric("Accuracy at 0.5", "27.91%")

    metric4, metric5, metric6 = st.columns(3)

    metric4.metric("Balanced Accuracy", "54.41%")
    metric5.metric("Precision", "100.00%")
    metric6.metric("Sensitivity / Recall", "8.82%")

    st.markdown(
        """
        **Interpretation**

        The ROC-AUC indicates that the model retains some ability
        to rank COVID-19 samples above healthy samples. However,
        at the default 0.5 threshold, sensitivity is very low:
        only 3 of 34 COVID-19 samples were classified correctly.

        Average Precision should be interpreted in the context of
        the high COVID-19 prevalence in this cohort (34 of 43).
        """
    )

    st.divider()

    st.subheader("3. External Confusion Matrix")

    cm = [[9, 0], [31, 3]]

    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(figsize=(6, 4))
    image = ax.imshow(cm, interpolation="nearest")

    ax.set_title("External Validation - Threshold 0.5")
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Healthy", "COVID-19"])
    ax.set_yticklabels(["Healthy", "COVID-19"])

    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, str(cm[i][j]),
                ha="center",
                va="center",
                color="black",
                fontsize=14
            )

    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown(
        """
        - True negatives: 9
        - False positives: 0
        - False negatives: 31
        - True positives: 3
        """
    )

    st.divider()

    st.subheader("4. External ROC Curve")

    roc_path = os.path.join(
        FIGURES_DIR,
        "GeneScope_AI_External_ROC.png"
    )

    if os.path.exists(roc_path):
        st.image(
            roc_path,
            caption="Independent external ROC curve",
            use_container_width=True
        )
    else:
        st.warning("External ROC curve image was not found.")

    st.subheader("5. External Precision-Recall Curve")

    pr_path = os.path.join(
        FIGURES_DIR,
        "GeneScope_AI_External_PR.png"
    )

    if os.path.exists(pr_path):
        st.image(
            pr_path,
            caption="Independent external precision-recall curve",
            use_container_width=True
        )
    else:
        st.warning("External precision-recall curve image was not found.")

    st.divider()

    st.subheader("6. Exploratory Classification Threshold Analysis")

    threshold = load_csv(
        os.path.join(
            RESULTS_DIR,
            "GeneScope_AI_External_Threshold_Analysis.csv"
        )
    )

    if threshold is not None and not threshold.empty:

        threshold = threshold.copy()

        numeric_columns = [
            "Threshold",
            "Accuracy",
            "Balanced Accuracy",
            "Precision",
            "Sensitivity",
            "F1 Score"
        ]

        for col in numeric_columns:
            if col in threshold.columns:
                threshold[col] = pd.to_numeric(
                    threshold[col], errors="coerce"
                )

        st.markdown(
            "Changing the classification threshold changes the "
            "trade-off between sensitivity and precision."
        )

        chart_metrics = st.multiselect(
            "Choose threshold metrics",
            [
                "Accuracy",
                "Balanced Accuracy",
                "Precision",
                "Sensitivity",
                "F1 Score"
            ],
            default=["Balanced Accuracy", "Sensitivity", "F1 Score"],
            key="external_threshold_metrics"
        )

        if chart_metrics:
            chart_data = threshold.set_index("Threshold")[chart_metrics]
            st.line_chart(chart_data)
        else:
            st.info("Select at least one metric to display the chart.")

        st.dataframe(
            threshold.style.format({
                "Threshold": "{:.3f}",
                "Accuracy": "{:.2%}",
                "Balanced Accuracy": "{:.2%}",
                "Precision": "{:.2%}",
                "Sensitivity": "{:.2%}",
                "F1 Score": "{:.2%}"
            }),
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download threshold analysis CSV",
            data=threshold.to_csv(index=False).encode("utf-8"),
            file_name="GeneScope_AI_External_Threshold_Analysis.csv",
            mime="text/csv"
        )

        st.warning(
            "Exploratory analysis only: thresholds were examined "
            "using the external cohort labels. Selecting a threshold "
            "based on these results does not provide an unbiased "
            "estimate of external performance. The default 0.5 "
            "threshold remains the primary reported evaluation."
        )

    else:
        st.error("External threshold analysis file could not be loaded.")

    st.divider()

    st.subheader("7. Individual External Predictions")

    predictions = load_csv(
        os.path.join(
            RESULTS_DIR,
            "GeneScope_AI_External_Predictions.csv"
        )
    )

    if predictions is not None and not predictions.empty:

        predictions = predictions.copy()

        st.write("Explore the predictions for all 43 external samples.")

        group_filter = st.selectbox(
            "Filter by actual group",
            ["All", "COVID-19", "Healthy"],
            key="external_group_filter"
        )

        if group_filter != "All":
            predictions = predictions[
                predictions["Actual_Label"] == group_filter
            ]

        search_sample = st.text_input(
            "Search sample ID",
            key="external_sample_search"
        )

        if search_sample:
            predictions = predictions[
                predictions["Sample"].astype(str).str.contains(
                    search_sample,
                    case=False,
                    na=False
                )
            ]

        st.dataframe(
            predictions,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download displayed prediction results",
            data=predictions.to_csv(index=False).encode("utf-8"),
            file_name="GeneScope_AI_External_Predictions_Filtered.csv",
            mime="text/csv"
        )

    else:
        st.error("External prediction results could not be loaded.")

    st.divider()

    st.subheader("8. Scientific Interpretation and Limitations")

    st.markdown(
        """
        **Important findings**

        1. The model achieved an external ROC-AUC of 0.8595.
        2. Default-threshold sensitivity was only 8.82%.
        3. The external cohort had a substantial class imbalance,
           with 34 COVID-19 samples and 9 healthy controls.
        4. Only 489 of the original 500 selected model features
           were shared with the external dataset.
        5. The difference between internal and external performance
           suggests a generalization gap.

        **Potential sources of generalization gap**

        - Differences in dataset populations and disease severity.
        - Differences in RNA-seq quantification and preprocessing.
        - Differences in sample composition and biological variation.
        - Small external healthy-control group.

        **Conclusion**

        The external evaluation demonstrates that high internal
        cross-validation performance does not guarantee reliable
        classification in an independent cohort. Further validation
        and model calibration would be required before any clinical use.
        """
    )

    st.error(
        "GeneScope AI is an academic research prototype and is not "
        "intended for medical diagnosis or treatment decisions."
    )




elif page == "Interactive Prediction":

    st.title("🧬 Interactive COVID-19 Prediction")

    st.write(
        "Upload a raw gene-expression count matrix to generate "
        "experimental predictions using the trained Logistic Regression model."
    )

    st.info(
        "Input format: rows = gene IDs, columns = samples, "
        "first column = Gene_ID. Use raw, non-negative RNA-seq counts."
    )

    model_path = os.path.join(
        MODELS_DIR, "genescope_logistic_regression.pkl"
    )

    if not os.path.exists(model_path):
        st.error("Saved model file was not found.")
        st.stop()

    artifact = load_model(model_path)
    model = artifact["model"]
    expected_features = artifact["feature_names"]
    positive_class = artifact["positive_class"]

    uploaded_file = st.file_uploader(
        "Upload raw gene-expression CSV",
        type=["csv"],
        key="prediction_upload"
    )

    if uploaded_file is not None:

        try:
            raw_counts = pd.read_csv(uploaded_file, index_col=0)

            if raw_counts.empty or raw_counts.shape[1] == 0:
                st.error("The uploaded file contains no usable samples.")
                st.stop()

            raw_counts.index = raw_counts.index.astype(str)
            raw_counts.columns = raw_counts.columns.astype(str)

            raw_counts = raw_counts.apply(
                pd.to_numeric, errors="coerce"
            )

            if raw_counts.isna().any().any():
                st.error(
                    "The matrix contains missing or non-numeric values. "
                    "Please upload a clean raw count matrix."
                )
                st.stop()

            if (raw_counts < 0).any().any():
                st.error("Negative expression counts are not allowed.")
                st.stop()

            # Aggregate duplicate gene IDs, if present
            raw_counts = raw_counts.groupby(
                level=0
            ).sum()

            library_sizes = raw_counts.sum(axis=0)

            if (library_sizes <= 0).any():
                st.error(
                    "At least one sample has a zero total library size."
                )
                st.stop()

            # CPM normalization followed by log2(CPM + 1)
            cpm = raw_counts.div(library_sizes, axis=1) * 1_000_000
            log_expression = np.log2(cpm + 1)

            # Align features with the original model
            expected_ids = [str(g) for g in expected_features]

            available_ids = set(log_expression.index)
            matched_ids = [
                gene for gene in expected_ids
                if gene in available_ids
            ]

            missing_ids = [
                gene for gene in expected_ids
                if gene not in available_ids
            ]

            if len(matched_ids) == 0:
                st.error(
                    "No training gene IDs matched the uploaded matrix. "
                    "Check that the file uses the same Entrez Gene IDs."
                )
                st.stop()

            # Put genes into exact model training order
            aligned = log_expression.reindex(
                expected_ids, fill_value=0
            ).T

            # Restore original feature-name types
            aligned.columns = expected_features

            st.subheader("Input Quality Check")

            col1, col2, col3 = st.columns(3)

            col1.metric("Uploaded samples", aligned.shape[0])
            col2.metric("Matched model genes", len(matched_ids))
            col3.metric("Missing model genes", len(missing_ids))

            coverage = len(matched_ids) / len(expected_features) * 100

            st.progress(coverage / 100)
            st.caption(f"Model feature coverage: {coverage:.2f}%")

            if coverage < 90:
                st.warning(
                    "Low gene coverage. Predictions may be unreliable. "
                    "Check the gene identifiers and dataset compatibility."
                )
            elif coverage < 100:
                st.warning(
                    f"{len(missing_ids)} model genes were absent and "
                    "were filled with zero after normalization."
                )
            else:
                st.success("All model features were matched.")

            # Predict
            predictions = model.predict(aligned)
            probabilities = model.predict_proba(aligned)

            classes = list(model.classes_)
            covid_column = classes.index(positive_class)

            results = pd.DataFrame({
                "Sample_ID": aligned.index,
                "Predicted_Class": [
                    artifact["classes"][int(p)]
                    for p in predictions
                ],
                "COVID_19_Probability": probabilities[:, covid_column],
                "Healthy_Probability": 1 - probabilities[:, covid_column]
            })

            results["COVID_19_Probability"] = (
                results["COVID_19_Probability"].round(4)
            )
            results["Healthy_Probability"] = (
                results["Healthy_Probability"].round(4)
            )

            st.subheader("Prediction Results")

            st.dataframe(
                results,
                use_container_width=True
            )

            covid_count = (
                results["Predicted_Class"] == "COVID-19"
            ).sum()

            healthy_count = (
                results["Predicted_Class"] == "Healthy"
            ).sum()

            col1, col2 = st.columns(2)
            col1.metric("Predicted COVID-19", int(covid_count))
            col2.metric("Predicted Healthy", int(healthy_count))


            # -----------------------------------------
            # PREDICTION VISUALIZATIONS
            # -----------------------------------------

            st.subheader("Prediction Distribution")

            prediction_counts = pd.DataFrame({
                "Samples": [
                    int(healthy_count),
                    int(covid_count)
                ]
            }, index=["Healthy", "COVID-19"])

            st.bar_chart(
                prediction_counts,
                y="Samples",
                color="#3985D6"
            )

            st.caption(
                "Number of samples assigned to each predicted class."
            )

            st.subheader("COVID-19 Probability Distribution")

            probability_values = results[
                "COVID_19_Probability"
            ].to_numpy()

            bin_edges = np.linspace(0, 1, 11)

            histogram_counts, _ = np.histogram(
                probability_values,
                bins=bin_edges
            )

            bin_labels = [
                f"{bin_edges[i]:.1f}–{bin_edges[i+1]:.1f}"
                for i in range(len(bin_edges) - 1)
            ]

            probability_distribution = pd.DataFrame({
                "Number of samples": histogram_counts
            }, index=bin_labels)

            st.bar_chart(
                probability_distribution,
                y="Number of samples",
                color="#16A36A"
            )

            st.caption(
                "Each bar represents the number of samples whose "
                "predicted COVID-19 probability falls within that range."
            )

            st.info(
                "These probabilities are model outputs, not calibrated "
                "clinical risk estimates."
            )

            st.download_button(
                "Download prediction results",
                results.to_csv(index=False),
                "GeneScope_AI_Interactive_Predictions.csv",
                "text/csv"
            )

            st.warning(
                "Research prototype only. These predictions are "
                "experimental model outputs, not clinical diagnoses. "
                "Performance may vary substantially across datasets."
            )

        except Exception as e:
            st.error(f"Could not process the uploaded matrix: {e}")


# -----------------------------------------
# FOOTER
# -----------------------------------------

st.sidebar.divider()
st.sidebar.caption("GeneScope AI | Bioinformatics + ML + XAI")
