# ♟️ LinkedIn Queens Solver

Solve LinkedIn's daily **Queens** puzzle straight from a screenshot.

The app reads the board image, figures out the colored regions with K-means clustering, and then solves the puzzle exactly as a binary integer program with [PuLP](https://coin-or.github.io/pulp/). It's wrapped in a small [Streamlit](https://linkedinqueenapplver-bbrlfdludjckbuaanmbghj.streamlit.app/) interface so you can try one of the bundled examples or upload your own board.

---

## The puzzle

Queens is played on an *n × n* grid split into *n* colored regions. You have to place *n* queens so that:

1. every **row** has exactly one queen,
2. every **column** has exactly one queen,
3. every **color region** has exactly one queen, and
4. no two queens **touch**, not even diagonally.

## How it works

The pipeline has three stages, all in [`solver_functions.py`](solver_functions.py).

### 1. Read the grid from the image

The image is divided into an equal *n × n* grid, and the pixel at the center of each cell is sampled as that cell's color (`extract_cell_colors`). Sampling the center keeps the grid lines and borders from polluting the color.

### 2. Find the color regions

The sampled colors are grouped with **K-means** (`find_best_clusters`). Each cluster becomes one region of the puzzle. The function can search a range of cluster counts and keep the one with the best **silhouette score**, though the app fixes it to *n* since a Queens board always has as many regions as rows.

`find_best_grid` can likewise try several grid sizes and keep the one with the lowest K-means inertia; the app currently pins this to the size you choose.

### 3. Solve it as an integer program

Once the board is a grid of labeled regions, the puzzle is a pure logic problem. Instead of writing a custom backtracking search, the solver (`solver` in `solver_functions.py`) describes the rules as a **binary integer linear program (ILP)** and lets an optimization solver find a placement that satisfies all of them.

#### Decision variables

Each cell $(i, j)$ gets one binary variable:

$$
x_{i,j} =
\begin{cases}
1 & \text{if a queen is placed on row } i \text{, column } j \\
0 & \text{otherwise}
\end{cases}
$$

An *n × n* board therefore has $n^2$ variables, for example 81 for a 9×9 puzzle. Because each variable can only be 0 or 1, adding up a group of them counts how many queens are in that group. That is what lets every rule be written as a simple linear sum.

#### Constraints

Let $R_k$ be the set of cells in color region $k$ (one K-means cluster).

| Rule | Constraint | Meaning |
| --- | --- | --- |
| One queen per row | $\sum_{j} x_{i,j} = 1 \quad \forall i$ | Each row contains exactly one queen |
| One queen per column | $\sum_{i} x_{i,j} = 1 \quad \forall j$ | Each column contains exactly one queen |
| One queen per region | $\sum_{(i,j) \in R_k} x_{i,j} = 1 \quad \forall k$ | Each color region contains exactly one queen |
| No diagonal touching | $x_{i,j} + x_{i+1,\,j\pm1} \le 1$ | Two diagonally adjacent cells can't both hold a queen |

The "no touching" rule only needs the **diagonal** constraints. Two queens that touch horizontally would share a row, and two that touch vertically would share a column, so the row and column constraints already rule those out.

Unlike classic N-Queens, queens here *can* share a longer diagonal as long as they aren't adjacent. That's why the constraint only compares each cell with its immediate diagonal neighbors and not the entire diagonal.

#### Objective

An ILP normally maximizes or minimizes something. The model maximizes the total number of queens, $\sum_{i,j} x_{i,j}$, but the row constraints already force that total to be exactly *n*. So the objective has no real effect: this is a **feasibility problem**, and any placement that satisfies every constraint is a valid answer. A well-designed Queens puzzle has exactly one such placement.

#### Solving

PuLP builds the model and passes it to **CBC** (COIN-OR Branch and Cut), an open-source solver that ships with PuLP. CBC first solves a relaxed version where variables may take fractional values between 0 and 1. It then branches on fractional variables, fixing them to 0 or 1, and adds cutting planes to prune impossible combinations until it reaches an all-integer solution.

Puzzles of this size have at most 144 variables (12×12) and a few hundred constraints, so CBC solves them almost instantly.

#### Reading the result

If CBC reports the status `Optimal`, the values of $x_{i,j}$ are collected into an *n × n* NumPy array of 0s and 1s, and the app draws an ✕ on every cell equal to 1. Any other status, such as `Infeasible`, means no placement satisfies the rules. That almost always means the board was misread, for example two regions merged into one cluster, so the function returns `None` and the app asks you to check the grid.

#### Why an ILP instead of backtracking?

A hand-written backtracking solver would also work. The ILP approach keeps the code **declarative**: each puzzle rule maps directly to one block of constraints, so the model is easy to read, check and extend. To add a rule you add a constraint, and you don't have to change any search logic.

## Getting started

The repo includes a [dev container](.devcontainer/devcontainer.json). Open it in a Codespace and the dependencies install automatically, the app starts on port 8501, and a preview opens on its own.

## Using the app

**Try an example.** On the *Choose an example* tab, click **Use** under any of the bundled boards (7×7 to 10×10).

**Or upload your own.** On the *Upload your own* tab:

1. Take a screenshot of the puzzle and **crop it tightly to the board**: just the colored squares, edge to edge, with no title, margins or outer border.
2. Keep it square and unrotated. The app warns you if the image is noticeably not square.
3. Set the **grid size** slider to match the board.
4. Upload the PNG or JPG.

Then click **📊 Detect grid** to see the regions the app found, and **♟️ Solve** to place the queens.

> **Why cropping matters:** the board is split into equal cells by pure geometry, so any extra margin shifts every cell and the colors get misread.

## Project structure

```
LinkedinQueensSolver/
├── .devcontainer/
│   └── devcontainer.json      # Codespaces / VS Code dev container setup
├── examples/                  # Sample boards used by the example gallery
│   ├── queens_7x7.png
│   ├── queens_8x8.png
│   ├── queens_9x9_a.jpg
│   ├── queens_9x9_b.jpg
│   └── queens_10x10.png
├── solver_functions.py        # Grid reading, color clustering, ILP solver, plotting
├── streamlit_app_queens.py    # Streamlit user interface
└── requirements.txt
```

## Using the solver from Python

You can skip the UI and call the functions directly:

```python
import cv2
from solver_functions import find_best_grid, find_best_clusters, solver, plot_grid_sol

n = 8
img = cv2.cvtColor(cv2.imread("examples/queens_8x8.png"), cv2.COLOR_BGR2RGB)

colors, positions, grid_shape = find_best_grid(img, fixed_clusters=n, grid_range=(n, n))
df, n_clusters, _ = find_best_clusters(colors, positions, cluster_range=(n, n))

solution = solver(n, df)          # n × n NumPy array of 0/1, or None if infeasible
print(solution)

fig = plot_grid_sol(df, grid_shape, n_clusters, solution)
fig.savefig("solution.png")
```

## Troubleshooting

**"No solution found."** Almost always a misread board. Check that the grid size matches the puzzle, and look at the *Detected regions* plot: if two regions merged or one got split, re-crop the screenshot more tightly.

**Regions look wrong.** Very similar colors (for example two pale shades) can land in the same cluster. A sharper, uncompressed PNG screenshot usually helps.

## Tech stack

Streamlit · OpenCV · scikit-learn · PuLP (CBC) · NumPy · pandas · Matplotlib

## Disclaimer

This is an independent hobby project and isn't affiliated with or endorsed by LinkedIn.
