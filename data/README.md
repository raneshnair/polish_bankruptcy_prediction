# Dataset

This project uses the **Polish Companies Bankruptcy Data** from the UCI Machine Learning Repository:

https://archive.ics.uci.edu/dataset/365/polish+companies+bankruptcy+data

## Download

1. Visit the link above and download the dataset (ARFF files, one per forecasting year, or use `ucimlrepo`).
2. Or via the `ucimlrepo` Python package:

```python
from ucimlrepo import fetch_ucirepo

dataset = fetch_ucirepo(id=365)
X = dataset.data.features
y = dataset.data.targets
```

3. Place the combined CSV as `data/data.csv` (this path is gitignored and won't be committed).

## Citation

Zięba, M., Tomczak, S. K., & Tomczak, J. M. (2016). Ensemble Boosted Trees with Synthetic Features Generation in Application to Bankruptcy Prediction. Expert Systems with Applications.
