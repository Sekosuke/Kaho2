# Kaho2

A **massive, state-of-the-art 2-parameter** addition model built with **JAX**.

## Project Structure

```text
.
├── create_dataset.py   # Generates 10,000 random addition pairs and writes dataset.py
├── dataset.py          # Generated training dataset ([x1, x2] -> y)
├── train.py            # Trains the 2-parameter model with jax.value_and_grad and saves kaho2.npz
└── model.py            # Kaho2Model inference wrapper
```

## Requirements

- Python 3.10+
- JAX

```bash
pip install jax
```

## Quick Start

### 1. Generate the Dataset (Optional)

A generated `dataset.py` is already included. To regenerate it (`N = 10000`, range `0 ~ 100`):

```bash
python create_dataset.py
```

### 2. Train the Model

Trains all **2 parameters** using MSE loss and vanilla gradient descent (`epochs = 60`, `lr = 1e-4`), then saves `w1` and `w2` to `model.npz`:

```bash
python train.py
```

### 3. Run Inference

```bash
python model.py
```

Output:

```text
2027.0
```

Usage in Python:

```python
from model import Kaho2Model

model = Kaho2Model.from_pretrained("model.npz")
print(round(model(2026, 1), 2))  # 2027.0
```

## How It Works

The model leverages its **2-parameter architecture** to approximate addition:

$$\hat{y} = w_1 \cdot x_1 + w_2 \cdot x_2$$

Minimizing Mean Squared Error (MSE):

$$\mathcal{L} = \frac{1}{N} \sum_{i=1}^{N} (\hat{y}_i - y_i)^2$$

With `jax.value_and_grad`, both parameters quickly converge toward `1.0`.

> Happy New Year
