# PostRL

**Language-model post-training for constrained energy dispatch**

PostRL explores how language models can make energy dispatch decisions under demand, capacity, cost, and emissions constraints. The project combines solver-generated supervision with an independent validator, allowing model outputs to be evaluated on whether the dispatch is physically valid, not just whether the response is well formatted.

## The task

Each example describes a one-hour dispatch interval with four energy sources: solar, wind, conventional generation, and battery discharge. The model must decide whether the task is feasible. For feasible tasks, it returns an allocation that meets demand at minimum cost while respecting source capacities and any emissions limit. For infeasible tasks, it returns a reason code.

The reference problem is a linear program: minimise total dispatch cost while meeting demand, staying within each source's capacity, and satisfying the emissions ceiling when one is present. Battery discharge is modelled as a bounded source; multi-period state-of-charge dynamics are outside the current scope.

## Approach

**Solver-labelled data.** A deterministic generator creates 2,000 training, 250 validation, 500 in-distribution test, and 500 out-of-distribution examples. The examples cover ordinary feasible, boundary, zero-demand, zero-capacity, capacity-infeasible, and emissions-infeasible cases. SciPy's HiGHS solver provides the reference allocations and feasibility labels. The OOD split changes demand, capacity, cost, and emissions ranges rather than relying on a random holdout.

**Parameter-efficient fine-tuning.** The base model is Qwen2.5-1.5B-Instruct. We use 4-bit NF4 QLoRA with double quantisation, FP16 compute, and rank-8 LoRA adapters on the attention projections. Completion-only loss masking ensures that the model is trained on the target JSON response rather than the prompt. The full run uses two NVIDIA Tesla T4 GPUs with NCCL Distributed Data Parallel, an effective batch size of 8, and two epochs (500 optimizer steps).

**Independent evaluation.** A separate validator checks JSON structure, feasibility decisions, demand balance, non-negative dispatch, source capacities, and emissions. For valid feasible allocations, cost is compared with the HiGHS optimum using a relative optimality gap. This separates response formatting, physical feasibility, and solution quality.

Training and evaluation flow:

~~~text
Dispatch instances -> HiGHS reference solutions -> QLoRA fine-tuning
        -> JSON dispatch decisions -> Independent constraint validation
        -> Feasibility, task-validity, and optimality metrics
~~~

## Results

Base and fine-tuned models are evaluated on the same 500-example test and OOD splits using greedy decoding and the independent validator.

| Split | Model | Feasibility accuracy | Task-valid rate |
|---|---|---:|---:|
| Test | Qwen2.5-1.5B base | 81.6% | 12.8% |
| Test | QLoRA SFT | **100.0%** | **69.8%** |
| OOD | Qwen2.5-1.5B base | 78.6% | 8.4% |
| OOD | QLoRA SFT | **99.0%** | **35.6%** |

Task-valid rate counts a feasible instance only when its allocation satisfies the physical constraints. An infeasible instance counts only when the model rejects it with the correct reason. It is therefore stricter than JSON validity or feasibility-classification accuracy.

The SFT model produced clean, schema-valid JSON on all 500 examples in each split. On feasible instances, it produced valid allocations for 259/410 test cases and 83/405 OOD cases. Of these, 202 test allocations and 83 OOD allocations were within a 0.1% relative cost gap of the reference optimum.

These results show a substantial improvement over the base model, particularly on the in-distribution test set. The OOD results also show that allocation quality is more difficult to transfer across a large change in operating conditions, which makes generalisation an important part of the next stage of the project.

## Reward design

The repository includes two reward formulations for studying constraint-aware post-training. The **strict reward** uses the independent validator and reference optimum, rewarding physically valid dispatch and penalising invalid allocations. The **permissive reward** is an intentionally weaker control: it scores response structure, demand balance, and a cost proxy without enforcing every physical constraint. Comparing these formulations provides a way to study whether a policy can exploit a reward that is easier to satisfy than the underlying dispatch task.

## Reproducibility

| Component | Location |
|---|---|
| Kaggle training and evaluation notebook | [postrl-v3.ipynb](notebooks/kaggle/postrl-v3.ipynb) |
| Dual-T4 training configuration | [sft_dual_t4_v3.yaml](configs/gridrl/sft_dual_t4_v3.yaml) |
| Single-T4 fallback configuration | [sft_single_t4.yaml](configs/gridrl/sft_single_t4.yaml) |
| Dataset configuration | [sft_v3.yaml](configs/gridrl/sft_v3.yaml) |
| Reference LP solver | [solver.py](src/gridrl/environment/solver.py) |
| Independent validator | [validator.py](src/gridrl/environment/validator.py) |
| Reward implementations | [reward.py](src/gridrl/rewards/reward.py) |

Install the dependencies and run the test suite:

~~~bash
pip install -r requirements-gridrl-sft.txt
PYTHONPATH=src python -m pytest -q
~~~

The full GPU workflow is provided in the Kaggle notebook. Smoke runs check the execution path; the reported results above come from the full 500-example test and OOD evaluations.

## License

MIT. See [LICENSE](LICENSE). Qwen2.5-1.5B-Instruct is subject to its upstream [model licence](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct).
