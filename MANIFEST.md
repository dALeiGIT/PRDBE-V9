# File manifest

Working filenames were kept where they carry the run order (`step1`–`step7`). Scripts that were
named by save path during development have been given descriptive names; the original name is in the
second column so that the history in the Zenodo deposit remains traceable.

| Original file | File in this repository | Role |
|---|---|---|
| `step1_read_data.py` | `step1_read_data.py` | Load the OpenNeuro .set files |
| `step2_beta2.py` | `step2_beta2.py` | First persistent homology pass on one group |
| `step3_beta2_tuning.py` | `step3_beta2_tuning.py` | Window and embedding parameter sweep |
| `step4_phase_space.py` | `step4_phase_space.py` | Joint phase space of three brains |
| `step5_final_beta2.py` | `step5_final_beta2.py` | Final beta2 computation, single group |
| `step6.py` | `step6.py` | Batch run over all three-person groups |
| `step7.py` | `step7.py` | Group-level aggregation and figures |
| `v9_crossbrain_validation.py` | `fig2_triad_composition.py` | Figure 2: origin composition of simplices |
| `save_path.py` | `fig1_carbon_irreducibility.py` | Figure 1: carbon-based panel from stored values |
| `save_path_3.py` | `fig4_ablation_silicon.py` | Figure 4: ablation panel from stored values |
| `re_extract.py` | `gpt2_extract_hidden.py` | Extract GPT-2 hidden states into .npy |
| `v9_cmi.py` | `gpt2_topology_cmi.py` | Persistent homology on GPT-2 hidden states |
| `v9_read_and_plot_2.py` | `gpt2_plot_from_hidden.py` | Read the saved states and draw the panels |
| `save_path_5.py` | `lstm_train.py` | Train three LSTM agents by deep Q-learning |
| `save_path_7.py` | `lstm_summary.py` | Post-training analysis and Figure 6 |
| `save_path_8.py` | `kuramoto_topology.py` | Kuramoto sweep and Figure 7 |
| `save_path_6.py` | `diffusion_control.py` | Diffusion negative control and Figure 8 |
| `make_fig9.py` | `make_fig9.py` | Figure 9: cross-substrate synthesis (new in this version) |

Figures map one to one onto the manuscript: `Fig1`–`Fig9`, and `FigA1` for the appendix.
