# Visualizations

This directory contains all visualizations and plots generated during the analysis.

## Generated Plots

When you run the Jupyter notebook (`hotel_cancellation_analysis.ipynb`), the following visualizations will be saved here:

### Exploratory Data Analysis (EDA)
- `target_distribution.png` - Distribution of cancellations vs non-cancellations
- `cancellation_by_hotel_type.png` - Cancellation rates by hotel type
- `lead_time_analysis.png` - Lead time distribution and impact on cancellations
- `deposit_type_impact.png` - Effect of deposit type on cancellation rates
- `feature_correlations.png` - Top features correlated with cancellations

### Model Performance
- `model_comparison.png` - Side-by-side comparison of all models
- `confusion_matrix_*.png` - Confusion matrices for each model
- `roc_curve_*.png` - ROC curves for each model
- `feature_importance_*.png` - Feature importance plots for tree-based models

### Results Summary
- `model_results_summary.csv` - CSV file with all model metrics

## Viewing Visualizations

All PNG files can be viewed directly in GitHub or any image viewer. The visualizations provide insights into:

1. **Data Patterns**: Understanding the booking data and cancellation behavior
2. **Feature Analysis**: Identifying which factors most influence cancellations
3. **Model Performance**: Comparing different machine learning approaches
4. **Business Insights**: Visual support for decision-making

## Notes

- Visualizations are generated automatically when running the notebook
- High-resolution (300 DPI) for professional presentation
- File names are descriptive and self-explanatory
- All plots use consistent styling and color schemes
