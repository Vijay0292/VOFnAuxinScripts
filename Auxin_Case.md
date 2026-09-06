# Reproducible auxin-growth case

Auxin is supplied at
one end, diffuses between cells, and decays. Cell growth responds to auxin,
turgor pressure, and wall resistance. Growth is anisotropic, so the tissue
elongates more strongly along its longitudinal axis.

It is not a VOF or CFD model. It is useful
for demonstrating the biochemical-to-growth coupling in a reproducible way.

From the repository root, run:

```powershell
py -3 src/python/virtual_leaf_auxin_case.py --steps 400 --output python_case_output
```

The command writes:

- `python_case_output/auxin_growth_case.png`
- `python_case_output/auxin_growth_timeseries.csv`

The calculation uses a fixed random seed (`7`) so the output is reproducible.
The main equations are:

```text
dA/dt = D Laplacian(A) - k A + S(x)
g(A) = (g0 + gA A/(K+A)) P/(P+lambda_wall)
L(t+dt) = L(t) exp(anisotropy g dt)
W(t+dt) = W(t) exp(g dt)
```

For a paper, report the grid (`48 x 18` cells), time step (`0.05`), diffusion
coefficient (`0.18`), auxin decay (`0.035`), turgor (`0.85`), wall resistance
(`0.55`), and random seed (`7`). These are dimensionless demonstration
parameters unless calibrated to experimental units.
