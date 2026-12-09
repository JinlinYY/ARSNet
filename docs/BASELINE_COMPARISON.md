# Benchmark protocol

All models are evaluated on the same DFT geometries using six composition-grouped folds. All facets, states, and trajectory frames within a composition family are assigned together. The training groups fit the models, the validation groups select settings or checkpoints, and the test groups measure held-out performance.

| Model | Configuration and training |
|---|---|
| Ridge | Standardized descriptors of the state, clean-surface composition, C/N distances to the surface, element-resolved smooth coordination, and C–N distance. Select the regularization strength from 0.1, 1, 10, and 100 on validation data. |
| PaiNN | Train from scratch with three message-passing layers, 128 hidden channels, 64 radial bases, and a 6 Å cutoff. Fit referenced energies and select by validation energy MAE. |
| GemNet-OC | Evaluate the OC20 S2EF checkpoint directly or fit its final linear energy readout on referenced energies while keeping the backbone frozen. Both settings use the pretrained direct force head. |
| DPA | Evaluate the pretrained checkpoint, fine-tune the last two descriptor layers and energy fitting network, or train ARSNet with the same trainable backbone layers and additional reaction-state supervision. |
| EquiformerV2 | Evaluate the pretrained checkpoint, fine-tune the last two blocks, final normalization, and energy and force heads, or train ARSNet with the same trainable backbone layers and additional reaction-state supervision. |

## Metrics

- **Total energy MAE.** Compare predictions with the DFT total energies. Convert referenced-energy predictions to the total-energy scale using the DFT clean-surface and elemental reservoir terms.
- **Endpoint adsorption-energy MAE with a DFT clean reference.** Compare geometrically eligible relaxed endpoints using the DFT clean-surface energy and a common CHON reservoir convention.
- **Endpoint adsorption-energy MAE with a predicted clean reference.** Evaluate the adsorbate endpoint and its clean surface with the same model. For total-energy outputs, subtract the elemental reservoir term after taking the difference. For referenced-energy outputs, take the difference directly.
- **Force MAE.** Average absolute prediction errors over unconstrained Cartesian components. Ridge and PaiNN use energy derivatives, as does DPA. EquiformerV2 and GemNet-OC use direct force heads.

Compute each MAE within a fold, then report the unweighted mean and sample standard deviation across folds. The pooled test sets contain 22,379 configurations, 1,632,687 free force components, and 119 eligible adsorption endpoints.
