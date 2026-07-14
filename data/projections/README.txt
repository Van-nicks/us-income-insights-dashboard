Objective 4 projection outputs
==============================

Files:
- pca_coords.csv
- umap_coords.csv
- tsne_coords.csv
- projection_joined.csv
- pca_loadings.csv
- pca_variable_importance.csv
- umap_cluster_labels.csv
- projection_summary.csv
- projection_quality.csv
- projection_params.json
- plots/

Method notes:
- PCA fitted on the full feature matrix for global structure and loadings
- UMAP fitted on a PCA basis for the full dataset to show nonlinear neighbourhoods
- t-SNE fitted on a stratified sample because the algorithm is expensive on 48k rows
- All outputs retain row_id for later Tableau linking
