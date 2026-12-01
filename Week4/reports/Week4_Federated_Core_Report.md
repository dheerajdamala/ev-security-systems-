# Week 4 — Federated Learning Core Report

**Implementations:** `E:\final\Week4\models\ovr_model.py`, `E:\final\Week4\federated\fl_core.py`, `E:\final\Week4\experiments\run_fl.py`

## Implemented Components
1. **Model (`OvRV2XModel`):** Shared 2-layer ReLU MLP backbone $\phi$ + $C$ decoupled one-vs-rest linear heads $\{h_c\}_{c=1}^C$, with `compute_ovr_loss`, `get_decomposed_state`, `compute_delta`, and `apply_delta`.
2. **RSU Partitioning (`partition_rsus_dirichlet`):** Dirichlet ($\alpha_{\text{Dir}} = 0.5$) non-IID partitioning over `train_df`.
3. **Local RSU Training (`train_local_rsu`):** Runs `Adam` over $E$ local epochs and returns decomposed $(\Delta_i^\phi, \{\Delta_{i,c}\})$.
4. **Reference Aggregation (`aggregate_fedavg`) & Class-Conditioned Aggregation (`aggregate_class_conditioned`):** Both share the identical `OvRV2XModel` and preprocessing pipeline.
5. **Checkpointing & Logging (`RunLogger`):** Saves `config_snapshot.yaml`, `metrics.jsonl`, `security_events.jsonl`, and `final_model.pt`.

