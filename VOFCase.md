# Leaf-based VOF-Auxin Coupling: Methods and Comparison

## Scope

This document specifies a reduced computational framework for comparing auxin-driven growth with and without a volume-of-fluid (VOF) water-fraction field. It also describes the proposed data exchange required to couple a leaf-shaped VirtualLeaf tissue to a VOF grid.

The Python implementation is intended as a transparent, reproducible proof-of-concept. It is not a replacement for the VirtualLeaf C++ mechanics solver and does not constitute a validated multiphase computational-fluid-dynamics model.

## 1. Reproducible Comparison

Run the comparison from the repository root:

```powershell
py -3 src/python/compare_vof_effect.py --steps 180 --output vof_comparison_output
```

The same random seed is used for both simulations, and the outputs are compared at the same model times. Because the two source models use different internal time steps, the no-VOF trajectory is interpolated onto the time points of the coupled trajectory.

| Configuration | Water fraction | Growth regulation | Fluid transport |
|---|---|---|---|
| No VOF | Not represented | Auxin-dependent growth | Not represented |
| With VOF | Cell-wise `alpha` in `[0, 1]` | Auxin- and water-dependent growth | Growth contributes to the advecting velocity |

Normalized longitudinal growth is defined as:

$$
G(t)=\frac{L(t)}{L_0},
$$

where $L_0$ is the initial length. The relative difference between the two configurations is:

$$
\Delta_G(t)=100\frac{G_{\mathrm{VOF}}(t)-G_{\mathrm{no\ VOF}}(t)}
{G_{\mathrm{no\ VOF}}(t)}.
$$

The comparison produces:

- `vof_comparison_output/vof_vs_no_vof_comparison.png`
- `vof_comparison_output/vof_comparison_timeseries.csv`
- `vof_comparison_output/summary.txt`

The observed difference is specific to the selected parameters and initial conditions. It is reported as a numerical sensitivity result, not as a general biological effect. Note it is not supported by calibration, replicate runs, and experimental data.

## 2. Implemented Coupled Prototype

Run the coupled case directly:

```powershell
py -3 src/python/virtual_leaf_coupled_case.py --steps 180 --output coupled_case_output
```

The implemented feedback sequence is:

```text
auxin concentration -> growth rate
water fraction alpha -> effective turgor -> growth rate
growth rate -> additional fluid velocity -> VOF advection -> updated alpha
```

The VOF field uses the following interpretation:

```text
alpha = 1       water-filled cell
alpha = 0       air-filled cell
0 < alpha < 1   interface or mixed cell
```

Under the current assumptions, the transported phase fraction satisfies:

$$
\frac{\partial \alpha}{\partial t}
+\nabla\cdot(\alpha\mathbf{u})=0.
$$

The model assumes constant phase density, no phase change, and no interphase mass transfer. The finite-volume donor-cell transport is implemented by `advect_fraction()` in `src/python/virtual_leaf_vof_case.py`.

The coupled case produces:

- `coupled_case_output/coupled_vof_auxin_case.png`
- `coupled_case_output/coupled_vof_auxin_timeseries.csv`

## 3. Proposed Leaf-based Coupling

In a leaf-based implementation, VirtualLeaf would provide the tissue geometry and cell state, while the VOF solver would provide the water fraction and fluid state. The exchange would occur at defined coupling times.

### 3.1 Tissue-to-VOF Transfer

For each coupling time step:

1. Export the polygonal geometry, centroids, and areas of VirtualLeaf cells.
2. Transfer updated node positions, growth, and division information.
3. Rasterize the cell polygons onto the VOF grid.
4. Construct a solid or tissue boundary mask and identify fluid-containing cells.
5. Update the VOF boundary conditions after tissue deformation or division.

For an area-weighted transfer from tissue cells to VOF cells:

$$
\alpha_j=\frac{1}{A_j}\sum_i A_{ij}\alpha_i,
$$

where $A_j$ is the area of VOF cell $j$ and $A_{ij}$ is the overlap area between tissue cell $i$ and VOF cell $j$.

### 3.2 VOF-to-Tissue Transfer

For each VirtualLeaf cell $i$, the local water fraction can be obtained by area-averaging the VOF field over the cell polygon:

$$
\bar\alpha_i=\frac{1}{A_i}\int_{\Omega_i}\alpha(x,y)\,dA.
$$

An illustrative effective-pressure relation is:

$$
P_i=P_{\mathrm{dry}}+
\bar\alpha_i(P_{\mathrm{wet}}-P_{\mathrm{dry}}).
$$

Auxin and water availability can then enter a growth law such as:

$$
g_i=\left(g_0+g_A\frac{A_i}{K_A+A_i}\right)
\frac{P_i}{P_i+\lambda_w}.
$$

The parameters $P_{\mathrm{dry}}$, $P_{\mathrm{wet}}$, $g_A$, and $\lambda_w$ must be calibrated before the equation is interpreted in physical units.

### 3.3 Geometry Feedback and Conservation

After VirtualLeaf advances the tissue:

1. Update cell polygons from the new node positions.
2. Add or remove polygons when cells divide or disappear.
3. Rebuild the VOF boundary mask.
4. Remap the phase fraction conservatively onto the updated grid.
5. Advance the VOF field using the updated boundary and velocity.

When there is no phase source or phase change, the water-volume error should be reported as:

$$
\varepsilon_V=
\frac{|V_{\mathrm{final}}-V_{\mathrm{initial}}|}
{V_{\mathrm{initial}}}.
$$

The proposed exchange loop is:

```text
VirtualLeaf geometry, auxin, and growth
                  |
                  v
VOF grid and updated tissue boundary
                  |
                  v
water fraction, velocity, and pressure
                  |
                  v
cell-level water availability and growth response
                  |
                  +------------- repeat -------------+
```

A suitable figure set consists of:

1. Auxin concentration by leaf cell.
2. Water fraction and the $\alpha=0.5$ interface.
3. Longitudinal growth with and without VOF.
4. Cell-level growth as a function of area-averaged water fraction.

The methods and results should report grid resolution, number of tissue cells, time step, total model time, initial and final water volume, number of mixed cells, auxin statistics, growth statistics, and the number of parameter or random-seed replicates.

## 4. Limitations

The current Python prototype does not solve pressure-based incompressible Navier-Stokes flow and does not include variable phase density, viscosity, surface tension, evaporation, condensation, interphase mass transfer, or conservative remeshing of a deforming leaf geometry. Its parameters are not calibrated to physical units.

We implemented a reduced VOF-auxin-growth demonstrator in which local water fraction modulates effective turgor and tissue growth contributes to the advecting velocity. The framework is intended for hypothesis generation and requires calibration, numerical verification, and experimental validation before quantitative biological conclusions can be drawn.

The current implementation should not be described as a validated predictor of water-air mixing or experimentally validated leaf growth.
