<div align="center">

<h1>2026 IEEE Big Data-Traffic Flow Bench</h1>

**Highway Traffic Benchmark (2026 IEEE Big Data Cup)**

[![Competition Page](https://img.shields.io/badge/Competition_Page-Kaggle-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/2026-ieee-big-data-traffic-flow-bench)

🔥 *Solving four tasks (traffic state reconstruction, congestion prediction, physical consistency, and OD estimation) from synthetic 5-minute data on 10 directional corridors.*

<table>
  <tr>
    <td align="center" width="170">🏆 <b>Rank</b></td>
    <td align="center" width="170"><b>Private</b></td>
    <td align="center" width="170">Public</td>
  </tr>
  <tr>
    <td align="center"><h3>111 / 801</h3></td>
    <td align="center"><h3>0.87105</h3></td>
    <td align="center"><h3>0.87309</h3></td>
  </tr>
</table>

Kaggle competition of the [2026 IEEE Big Data Cup](https://bigdataieee.org/BigData2026/cup/) · **Top 13.9%**

</div>

## Results

| Public | Private | Rank |
| ---: | ---: | :--- |
| 0.87309 | 0.87105 | 111 / 801 |

### Public Baseline Score Breakdown

Reference values on validation, as listed in the organizers' [BASELINES.md](https://github.com/jacky850/trafficflowbench-public/blob/main/docs/BASELINES.md). Each contribution is computed as "weight × score." Per-task scores are not disclosed for the EXP00 Kaggle submission.

| Task | Weight | Baseline score | Contribution to total |
| :--- | ---: | ---: | ---: |
| 1 State reconstruction | 0.35 | 0.6929 | 0.2425 |
| 2 Congestion prediction | 0.30 | 0.3017 | 0.0905 |
| 3 Physical consistency | 0.15 | 0.3549 | 0.0532 |
| 4 OD estimation | 0.20 | 0.8359 | 0.1672 |
| **Total** | **1.00** | — | **0.5534** |

## Competition Overview

### Tasks

The total score is a weighted sum of the four tasks. Each task is computed on 10 panels: the two directions of each corridor are averaged first, and then the 5 corridors are averaged.

$$
S_{\mathrm{total}} = 0.35\,S_{\mathrm{state}} + 0.30\,S_{\mathrm{queue}} + 0.15\,S_{\mathrm{physics}} + 0.20\,S_{\mathrm{ODME}}
$$

| Task | Weight | Description | Local CV |
| :--- | ---: | :--- | :--- |
| 1 State reconstruction | 0.35 | Restore speed and flow in masked cells (speed RMSE and per-lane flow RMSE) | `S_state`: validated on the last month of train (2031-02) |
| 2 Congestion prediction | 0.30 | Predict congestion (0/1) 30 minutes ahead from 60 minutes of history (spatiotemporal IoU) | EXP07: IoU on pseudo windows in February with proxy labels (ongoing 390 windows, onset 235 windows). Used as a reference |
| 3 Physical consistency | 0.15 | Whether Task 1 values follow the fundamental diagram and vehicle conservation (no submission rows) | `S_FD` and a local approximation of `S_LWR` (since boundary flows are not public; from EXP03) |
| 4 OD estimation | 0.20 | Estimate path flows from link counts and weak priors | `S_link` only (the others require true path flows, which are not public) |

## Approach

### Tasks 1 & 3

A single 2D U-Net over time × road is trained across all panels to restore masked speed and flow. It also outputs density, pulling the answer toward consistency with density, which also raises the Task 3 (physical consistency) score.

### Task 2

Segments where congestion is about to start (onset) and segments where it is already ongoing (ongoing) are predicted separately. For both, the probabilities of LightGBM and a time-series model on the road graph (DCRNN-style), among others, are averaged and thresholded at 0.5 to decide congestion.

### Task 4

Path flows are solved from segment flows and priors with prior-regularized non-negative least squares.
