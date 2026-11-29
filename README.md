# NeuroWeaver — Cost-Aware PyTorch Deep Learning Graph Compiler

> **Technical Showcase & Benchmark Overview** *(UW–Madison Summer AI Laboratory, Jun – Aug 2026)*  
> **Team:** Chenning Cai *(Compiler Architecture & Cost Model)* · Kishan *(Execution Pipeline & GPU Profiling)* · Natalie *(Validation & Greedy Optimization)*  
> *Note: The full codebase is maintained in a private UW–Madison SAIL team repository. This showcase documents the system architecture, cost formulation, core graph-rewriting passes, and cross-GPU cluster benchmarks.*

<!-- If you upload the 2-minute demo video to YouTube (Unlisted), uncomment the line below -->
<!-- **[▶ Watch 2-Minute End-to-End Demo Video](https://youtu.be/your-video-id)** -->

## Overview
Deep learning inference workloads frequently waste execution time on kernel-launch overhead and redundant GPU global-memory round-trips between consecutive operators. **NeuroWeaver** is an automatic, cost-aware graph compiler built on **PyTorch (`torch.fx`)** that traces standard `nn.Module` graphs, evaluates candidate operator fusions under explicit GPU memory budgets, and returns a numerically verified optimized model with zero user code changes.

Benchmarked across **12+ GPU architectures** (including NVIDIA **A100, H100, H200, L40S, and RTX Pro 6000 Blackwell**) on UW–Madison's Center for High Throughput Computing (**CHTC**) cluster, NeuroWeaver achieves up to **16.7% latency reduction on NVIDIA A100** while guarding against fusion regressions on compute-bound or small-batch workloads.

## End-to-End Compilation Pipeline

```text
PyTorch nn.Module
       │
       ▼
[1. Symbolic Tracing & IR Rewriting]  ──  torch.fx graph tracing, Conv+BN weight folding,
       │                                  and operator fusion passes
       ├─────────────────────────────┐
       ▼                             ▼
[2a. Planner: Strategy Search]  [2b. Tester: Greedy Search]
 Analytical cost model J(s)      Measurement-driven search
 under GPU memory budget         on bottleneck operators
       └──────────────┬──────────────┘
                      ▼
[3. GPU Profiling & 3-Tier Verification]
 Per-node & end-to-end timing + structural & numerical equivalence checks
                      │
                      ▼
[4. Containerized Cluster Benchmarking]
 Docker + HTCondor (condor_submit) across 12+ GPU architectures on CHTC
```

## My Core Technical Contributions

### 1. Analytical Cost Model & Strategy Search
To score candidate transformations (*baseline*, *operator fusion*, *recomputation*) before execution under strict memory limits, I formulated a normalized multi-objective cost function with a polynomial memory-violation barrier:

$$J(s) = \alpha \frac{L(s)}{L_{\text{base}}} + \beta \frac{M(s)}{M_{\text{base}}} + \lambda \cdot \max\!\left(0,\, M(s) - M_{\text{limit}}\right)^p$$

- $L(s), M(s)$: candidate latency and peak GPU memory footprint normalized against unoptimized baselines ($L_{\text{base}}, M_{\text{base}}$).
- $\alpha, \beta$: trade-off weights balancing execution speed and memory footprint.
- $\lambda \cdot \max(0, M(s) - M_{\text{limit}})^p$: hard barrier ($\lambda = 10^5, p = 2$) preventing out-of-memory execution plans.
- **Small-Batch Regression Guard:** Detects launch-overhead regimes (e.g., small-batch MLPs with batch size $\le 32$ and baseline latency $< 0.30\text{ ms}$) and bypasses fusion when wrapper overhead outweighs memory-bandwidth savings.

### 2. `torch.fx` Graph Rewriting & Conv+BN Weight Folding
Designed the symbolic graph passes that rewrite `fx.GraphModule` topology and fold BatchNorm parameters directly into Conv2d weights at inference time:

```python
# Exact Conv2d + BatchNorm2d weight folding (inference mode)
invstd = bn.weight / torch.sqrt(bn.running_var + bn.eps)
w_fused = conv.weight.view(conv.out_channels, -1) * invstd.reshape(-1, 1)
b_fused = (b_conv - bn.running_mean) * invstd + bn.bias
```

```python
# Downstream-first torch.fx graph rewriting (Linear -> ReLU fusion)
with graph.inserting_before(linear_node):
    fused_node = graph.call_module(fused_name, args=linear_node.args, kwargs=linear_node.kwargs)
relu_node.replace_all_uses_with(fused_node)
graph.erase_node(relu_node)    # erase downstream consumer first
graph.erase_node(linear_node)  # then upstream producer
graph.lint()
fx_model.recompile()
```

### 3. Containerized CHTC / HTCondor Benchmarking
Packaged the compiler, profiler, and benchmark suite into a reproducible Docker image (`condor_submit neuroweaver_gpu.sub`) for unattended cross-hardware sweeps on UW–Madison's CHTC cluster. Every latency measurement averages **100 timed runs after 20 warm-up iterations**.

## Experimental Results

### Data-Center GPU: NVIDIA A100 (CHTC Cluster)
![NeuroWeaver Fusion Impact on NVIDIA A100](assets/benchmark_a100.png)

### Desktop GPU: NVIDIA RTX 5060
![NeuroWeaver Fusion Impact on NVIDIA RTX 5060](assets/benchmark_rtx5060.png)

### Cross-Hardware Latency Reduction Summary
*(Positive % = faster than unoptimized PyTorch baseline; 20 warm-ups + 100 timed runs)*

| Workload | Batch Size | NVIDIA A100 (Data Center) | NVIDIA RTX 5060 (Desktop) | Key Observation |
| :--- | :---: | :---: | :---: | :--- |
| **MLP** | 16 | -0.5% | +0.9% | Small-batch launch overhead; planner guards against regression |
| **MLP** | 64 | +1.9% | +3.4% | Moderate memory-traffic reduction |
| **MLP** | 128 | +4.9% | **+6.3%** | Speedup scales with higher batch occupancy |
| **CNN** | 16 | +10.8% | +5.6% | Strong Conv+BN folding payoff |
| **CNN** | 64 | **+16.7%** | +3.8% | Peak speedup on high-bandwidth data-center GPU |
| **CNN** | 128 | +4.8% | +5.1% | Consistent improvement across GPU tiers |
| **ResNet-18** | 16 / 64 / 128 | -1.1% / +0.4% / +0.3% | -0.9% / 0.0% / -0.1% | Compute-bound; optimizer avoids unprofitable rewrites |

**Takeaway:** Optimization rankings shift across architectures (`cnn@64` peaks at **+16.7%** on A100 while `mlp@16` dips slightly), confirming the necessity of hardware-aware search over static fusion rules.

## 3-Tier Correctness Verification
Every transformation passes staged equivalence checks before being accepted:
1. **Structural Integrity (~ms, per rewrite):** Validates graph topology, node signatures, and tensor shapes via `graph.lint()`.
2. **Per-Round Numerical Check (~s, per round):** Executes the candidate graph and verifies output tensor equivalence against the baseline.
3. **Full Pre-Release Suite (~min, before shipping):** Automated regression testing (`tests/test_correctness.py`) across batch sizes, modes, and precisions.

## Presentation & Artifacts
- **[Final Showcase Slides (PDF)](slides/NeuroWeaver_Overview.pdf)**
- *Detailed architecture walkthrough available upon request.*

## Tech Stack
`Python` · `PyTorch (torch.fx)` · `CUDA Profiling` · `Docker` · `HTCondor` · `CHTC GPU Clusters`# NeuroWeaver-Overview