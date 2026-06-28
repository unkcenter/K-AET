# K-AET: A Physics-Informed, Decentralized State Estimation and Consensus Optimization Framework for Radially Heterogeneous Smart Grids

Traditional decentralized Energy Management Systems (EMS) based on standard Alternating Direction Method of Multipliers (ADMM) struggle under real-world operational challenges, such as unobservable nodes (telemetry outages), high-resistance line segments, and communication latencies. 

The K-AET (Kalman-Assisted Event-Triggered) framework is a decentralized, edge-computing architecture designed for highly heterogeneous radial distribution grids. It integrates a Physics-Informed Kalman Filter (PI-KF) that utilizes local non-linear DistFlow physics to reconstruct unobservable node voltages during sensor failures, preventing state-freezing. Additionally, it features a recursive Dynamic Branch Flow calculation to map cascading voltage drops down the radial tree using real-world Per-Unit ($R_{pu}$, $X_{pu}$) line segment characteristics.

---

## Mathematical Formulation

The framework integrates grid physics directly into both the state-estimation (Kalman) and optimization (ADMM) layers.

### 1. Dynamic Branch Flow Mapping
In a radial tree graph, the power flowing through a branch $(p, i)$ connecting a parent node $p$ to node $i$ is not merely the local consumption of node $i$. It is the summation of the net power injection of node $i$ plus all its downstream descendants:

$$P_{ij} = - \sum_{k \in \mathcal{D}_j} P_k^{\text{optim}}$$

$$Q_{ij} = - \sum_{k \in \mathcal{D}_j} Q_k^{\text{optim}}$$

Where $\mathcal{D}_j$ is the set containing node $j$ and all its descendants in the radial tree. The framework implements a recursive tree-traversal function to compute these branch flows dynamically.

### 2. Physics-Informed Kalman Filtering (PI-KF)
To solve the state-locking of unobservable nodes during sensor outages, the standard temporal transition prediction ($V_k \approx V_{k-1}$) is replaced with non-linear AC DistFlow branch equations. 

The prediction step for node $i$ with parent $p$ is formulated as:

$$\hat{V}_{i, \text{pred}}^2 = V_{p}^2 - 2(R_{pi} P_{pi} + X_{pi} Q_{pi}) + \frac{(R_{pi}^2 + X_{pi}^2)(P_{pi}^2 + Q_{pi}^2)}{V_p^2}$$

$$\hat{V}_{i, \text{pred}} = \sqrt{\max\left(0.4, \hat{V}_{i, \text{pred}}^2\right)}$$

If sensor telemetry ($V_{\text{sensor}}$) is active, the measurement is fused with the prediction:

$$K_k = \frac{P_{k \mid k-1}}{P_{k \mid k-1} + R_i}$$

$$V_{i, \text{est}} = \hat{V}_{i, \text{pred}} + K_k (V_{\text{sensor}} - \hat{V}_{i, \text{pred}})$$

If the sensor fails ($V_{\text{sensor}} = \text{None}$), the update step is bypassed and the state estimate relies entirely on the physics-informed prediction:

$$V_{i, \text{est}} = \hat{V}_{i, \text{pred}}$$

This prevents the node's estimated state from locking at nominal voltage during communication or hardware failures.

### 3. Stabilized ADMM with Real Line Impedances
The non-linear AC loss feedback error is damped via a low-pass filter to prevent delayed-feedback oscillations under communication lag or packet dropouts:

$$E_{\text{stable}}^{(k)} = \alpha \left( V_{i, \text{est}}^2 - V_{\text{linearized}}^2 \right) + (1 - \alpha) E_{\text{stable}}^{(k-1)}$$

This damped error modifies the nominal power anchor, while the ADMM consensus terms are preserved in the numerator to prevent the power dispatch from decaying to zero:

$$P_i^{(k+1)} = \frac{P_i^{\text{nominal}} \cdot \left(1 + E_{\text{stable}}^{(k)}\right) + \rho \sum_{j \in \mathcal{N}_i} \left( z_{ij}^{(k)} - u_{ij}^{(k)} \right)}{1 + \rho |\mathcal{N}_i|}$$

---

## Validation Benchmark: IEEE 13-Node System

The framework is validated against the standard IEEE 13-Node Test Feeder under simulated cyber-physical degradation:
* 20% constant packet loss in peer-to-peer communications.
* Complete sensor outage on node `671` (the heaviest load node in the system).

### Performance Summary
* **Global Average Voltage Error:** 0.449% compared to the exact non-linear AC Power Flow ground truth.
* **Sensor Outage Mitigation:** Under a total telemetry blackout on node `671` (ground truth of $0.87520 \text{ pu}$), the PI-KF successfully reconstructed the voltage to $0.88061 \text{ pu}$ (a local error of only 0.618%), preventing downstream error propagation.

---

## Getting Started

### Prerequisites
* Python 3.x
* NumPy

### Running the Simulation
Clone the repository and run the main simulation file to verify the framework convergence and error analysis:

```bash
python main.py
```
# License
This project is licensed under the GNU General Public License v3.0 - see the LICENSE file for details.
