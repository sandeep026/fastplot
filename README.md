# `fastplot`

An ultra-lightweight, high-speed 2D vector plotting library built directly on `pycairo` and `NumPy`. Designed specifically for trajectory optimization, numerical simulation diagnostics, and batch scientific reporting—without Matplotlib's startup lag, memory overhead, or GUI backend bloat.

---

## Features

* **C-Speed Vector PDFs:** Streams NumPy arrays straight into Cairo's PDF engine in milliseconds.
* **Automatic Notebook Previews:** Renders crisp inline PNG previews in Google Colab and Jupyter while simultaneously saving vector PDFs to disk.
* **Domain-Ready Primitives:** Built-in support for continuous lines, zero-order hold step plots, scatter overlays, logarithmic Y-axes (`logy`), and sparse matrix `spy()` plots.
* **Massive Array Safe:** Built-in min-max bucket downsampling preserves exact peaks and valleys on 500k+ point trajectories while keeping PDF file sizes tiny.
* **Crash-Proof Data Cleaning:** Automatically filters `NaN`, `Inf`, and non-positive log values before rendering.

---

## Installation

`fastplot` requires only `numpy` and `pycairo`:

```bash
pip install numpy pycairo
```

Place `fastplot.py` in your project directory or install it locally as an editable package.

---

## Quick Start

```python
import numpy as np
from fastplot import PDFReport

t = np.linspace(0, 1, 500)
t_nodes = np.linspace(0, 1, 40)

with PDFReport("diagnostics.pdf") as pdf:
    # Page 1: Stacked trajectory & control plots
    ax1 = pdf.add_plot(xlabel="time", ylabel="x0", title="State Trajectory")
    ax1.line(t, np.sin(6 * t), label="Continuous")
    ax1.scatter(t_nodes, np.sin(6 * t_nodes), label="Nodes")

    ax2 = pdf.add_plot(xlabel="time", ylabel="u0")
    ax2.step(t_nodes, 0.5 * np.cos(10 * t_nodes), label="Control (ZOH)")
    ax2.line(t, 0.5 * np.cos(10 * t), dashed=True, label="Reference")

    # Page 2: Logarithmic error & matrix sparsity
    pdf.new_page()

    ax3 = pdf.add_plot(xlabel="time", ylabel="|Error|", logy=True, legend="bottom-right")
    ax3.line(t, np.abs(1e-7 * np.sin(20 * t)) + 1e-10, label="Residual")

    rows = np.arange(500)
    cols = np.minimum(rows + 5, 499)
    pdf.add_spy(rows, cols, shape=(500, 500), title="Jacobian Sparsity")
```

---

## API Reference

### `PDFReport(filename="report.pdf", width=760, row_height=310, inline=True)`

Context manager that manages PDF pages, automatic vertical sizing, and notebook rendering.

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `filename` | `str` or `io.BytesIO` | `"report.pdf"` | Output file path. Pass `io.BytesIO()` to render in-memory only without writing to disk. |
| `width` | `int` | `760` | Page width in points. |
| `row_height` | `int` | `310` | Height allocated per stacked plot row. Page height scales automatically (`rows * row_height`). |
| `inline` | `bool` | `True` | Automatically displays each completed page inline inside Jupyter / Google Colab notebooks. |

#### Methods
* **`pdf.add_plot(xlabel="", ylabel="", title="", logy=False, legend="top-left", xlim=None, ylim=None)`**
  Appends a new 2D plot row to the current page and returns a `Plot` object.
  * `legend`: `"top-left"`, `"top-right"`, `"bottom-left"`, `"bottom-right"`, or `None` to hide.
  * `xlim` / `ylim`: Optional `(min, max)` tuples to override auto-scaling.
* **`pdf.add_spy(rows, cols, shape, title="Sparsity")`**
  Appends a square sparse matrix visualization (`row 0` at top, column indices along top border).
* **`pdf.new_page()`**
  Renders all queued plots onto the current page, displays the inline preview (if enabled), and starts a fresh PDF page.
* **`pdf.save()`**
  Finalizes and closes the PDF file (called automatically when exiting a `with PDFReport(...)` block).

---

### `Plot` Series Methods

Returned by `pdf.add_plot()`. Multiple series can be overlaid on the same plot.

* **`ax.line(x, y, label=None, dashed=False, color=None, max_points=4000)`**
  Plots a continuous line. Arrays larger than `max_points` are automatically downsampled via min-max bucketing to preserve peaks while keeping vector paths fast. Set `max_points=None` to disable downsampling.
* **`ax.step(x, y, label=None, dashed=False, color=None)`**
  Plots a zero-order hold (piecewise constant) step curve—ideal for discrete control inputs.
* **`ax.scatter(x, y, label=None, color=None, radius=2.5)`**
  Plots discrete circular markers.

*(Note: `color` accepts an RGB tuple of floats in `[0, 1]`, e.g., `(0.8, 0.2, 0.2)`. If omitted, colors cycle automatically through a built-in 5-color scientific palette).*

---

## Cookbook & Recipes

### 1. Plotting CasADi Matrix Sparsity (`SX`, `MX`, `DM`)
Keep CasADi decoupled from `fastplot` using a lightweight triplet extractor:

```python
import casadi as ca
from fastplot import PDFReport

def casadi_spy_data(mat, drop_zeros=False):
    if drop_zeros and isinstance(mat, ca.DM):
        mat = ca.sparsify(mat)
    sp = mat if hasattr(mat, "get_triplet") else mat.sparsity()
    rows, cols = sp.get_triplet()
    return rows, cols, sp.shape

with PDFReport("nlp_sparsity.pdf") as pdf:
    pdf.add_spy(*casadi_spy_data(J), title="Constraint Jacobian")
    pdf.add_spy(*casadi_spy_data(H), title="Lagrangian Hessian")
```

### 2. Notebook-Only Mode (Zero Disk Writes)
When iterating rapidly in Google Colab without needing a saved PDF file:

```python
import io
from fastplot import PDFReport

with PDFReport(io.BytesIO(), inline=True) as pdf:
    ax = pdf.add_plot(xlabel="x", ylabel="y")
    ax.line(x, y)
```

### 3. Batch / Headless Server Mode
Disable IPython display hooks when running automated solver sweeps on a headless machine:

```python
with PDFReport("batch_run_01.pdf", inline=False) as pdf:
    ax = pdf.add_plot(xlabel="t", ylabel="state")
    ax.line(t, state)
```

---

## Known Design Constraints

* **Vertical Stack Only:** Each page arranges plots in a single column (`1 x N`).
* **Plain Text Labels:** Axis labels and titles render as standard serif strings (no LaTeX parser overhead).
* **Single Y-Axis:** Dual Y-axes (`twinx`) are not supported; stack separate rows instead for variables with different units.
