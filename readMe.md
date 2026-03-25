# Chocolate sales performance (PyTorch)

Classifies sales rows as **High**, **Medium**, or **Low** performance from amount percentiles (33rd / 67th), using a small feedforward network on one-hot categoricals plus numeric features (month, year, boxes shipped, price per box, season).

## Requirements

- Python 3.10+
- `torch`, `pandas`, `scikit-learn`
- `Chocolate_Sales.csv` in this directory (same layout as training: `Amount`, `Date`, `Sales Person`, `Country`, `Product`, `Boxes Shipped`, etc.)

## Train (creates `./model/`)

```bash
python main.py
```

Saves `sales_model.pth`, `scaler.pkl`, `feature_columns.pkl`, `model_config.pkl`.

## Inference (no training)

Use the same scikit-learn major version as when `scaler.pkl` was produced, or retrain after upgrading to avoid unpickle warnings.

```bash
uv run --with torch --with pandas --with scikit-learn python predict.py
```

```bash
uv run --with torch --with pandas --with scikit-learn python filter.py
```

`filter.py` needs the CSV. `predict.py` demo uses only `./model/`.

## Use in code

```python
from predict import SalesPredictor
p = SalesPredictor("./model")
label, probs = p.predict("Name", "UK", "Product", "15/06/2023", boxes_shipped=200, amount=10000)
```

## Layout

| File        | Role |
|------------|------|
| `main.py`  | Train + save artifacts |
| `model.py` | `SalesPerformanceClassifier`, `get_season` |
| `predict.py` | Load model, single-row prediction |
| `filter.py`  | Batch predictions + filters on CSV |

## License

Add a `LICENSE` file if you publish the repo.
