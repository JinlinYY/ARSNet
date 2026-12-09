# ARSNet methods

## Configurations, states, and energy references

The eight states are the clean surface, CO, CHO, NH2, CO + NH2, CHO + NH2, CONH2, and HCONH2. Each configuration comprises atomic numbers, coordinates, a periodic cell, and adsorbate roles. Trajectory frames provide DFT energy and force supervision. Eligible relaxed endpoints on the same surface provide cross-state supervision.

Let $E_s$ and $E_*$ denote the total energies of a configuration and its clean surface. EquiformerV2 learns the referenced energy $U_s=E_s-E_*-\sum_Z n_{s,Z}\mu_Z$, where $n_{s,Z}$ is the count of adsorbate element $Z$. The H, C, N, and O constants are −3.477, −7.282, −8.083, and −7.204 eV, respectively. DPA learns total energies. For a balanced linear combination on one surface, the clean-surface offset and each elemental term cancel.

## Role-aware local encoding

Each backbone first encodes the full structure. The local encoder distinguishes the carbon-containing fragment, nitrogen-containing fragment, nearby metal, and remaining metal. For a structure with adsorbates, nearby metal lies within a minimum-image distance of 3 Å of an adsorbate atom. For a clean surface, it lies within 2 Å of the highest atom along the surface normal. Adsorbate hydrogen is assigned to the fragment of its nearest adsorbate heavy atom.

On the 128-dimensional scalar features of the local atoms, add a learned role embedding and apply four-head self-attention with a 5 Å distance mask, followed by a residual addition and layer normalization. Pool the carbon, nitrogen, and nearby-metal groups separately using learned softmax weights. Concatenate the three pooled vectors and three presence flags, then project from 387 to 128 dimensions. An absent role contributes a zero vector and its presence flag.

A zero-initialized linear map of the enhanced atomic features adds a residual to the backbone features of local atoms. For EquiformerV2, the residual updates the scalar component of the final normalized spherical representation. The original energy head and direct equivariant force head read the updated representation. For DPA, the residual updates the invariant descriptor before the fitting network. DPA obtains forces from the negative coordinate gradient of the energy. Each single-structure prediction is computed independently.

## Atom-aligned structural changes

Use the shared slab indices for substrate atoms, with the ordered elemental sequence checked against the parent slab. Unique adsorbate C, O, and N atoms are matched by identity. Hydrogen contributes to local geometry and attention. Cross-state pairs use matched heavy atoms and substrate atoms only.

For a directed state pair, retain the common atom identifiers whose atoms belong to the local region in at least one endpoint. For each retained atom, concatenate the source and target atomic features and their signed difference, then append the same three quantities for the geometric descriptors. Each endpoint descriptor records minimum distance, smooth coordination, and availability for H, C, N, O, and metal neighbors. Minimum distances use periodic minimum images, are capped at 12 Å, and are divided by 5. A neighbor at distance $d_{ij}$ contributes $[1+\exp(8(d_{ij}-1.2(r_i+r_j)))]^{-1}$ to the coordination number, where $r_i$ and $r_j$ are covalent radii. The summed coordination is divided by 6.

Project the concatenated input with a SiLU multilayer perceptron, add a learned directed-pair embedding, and apply gated pooling across atoms. An invalid or empty mapping supplies a zero vector with an explicit validity flag. For each carbon pathway, align both single-adsorbate states with the coadsorbed state and align the coadsorbed state with the bonded state. This yields six directed comparison types in total.

## Balanced reaction relations

For $X$ equal to CO or CHO, let $P_X$ be CONH2 or HCONH2, respectively. For the same metal surface, the target energy contrasts are

$$
\Delta_{\mathrm{coads}}=E_{X+\mathrm{NH_2}}+E_*-E_X-E_{\mathrm{NH_2}},
\qquad
\Delta_{\mathrm{CN}}=E_{P_X}-E_{X+\mathrm{NH_2}}.
$$

The reported prediction applies the same signed coefficients to the independent state energy predictions. A negative contrast indicates energetic stabilization under the specified comparison. The contrasts are endpoint electronic energy differences.

The auxiliary head embeds the state identity, endpoint role, and signed coefficient for each state token. A relation-specific query incorporates the relevant atom-aligned change vectors and their validity flags. Two four-head attention layers read the endpoint tokens, using residual connections and layer normalization. A scalar readout predicts the auxiliary contrast. For example, CHO coadsorption reads four endpoints and two directed changes, whereas subsequent HCONH2 formation reads two endpoints and one directed change. Adding the two reported contrasts cancels the shared coadsorbed-state energy.

## Optimization and grouped evaluation

The per-frame loss combines absolute energy error (weight 4) and the mean Euclidean error in the masked force vectors of mobile atoms (weight 100), divided by 2.88731718. An atom contributes to the force term if at least one coordinate is free. Every 32 frame steps, a valid training relation contributes a loss weighted by 0.2. The relation loss uses Smooth L1 for the reported contrast error and auxiliary contrast error, plus 0.1 times Smooth L1 between the two predictions.

AdamW uses a learning rate of $10^{-5}$ for trainable backbone parameters and $10^{-4}$ for the added modules, with weight decay $10^{-4}$. EquiformerV2 updates its final two blocks, terminal normalization, and energy and force heads. DPA updates the last two descriptor layers and the energy fitting network.

The six folds group data by material composition. Checkpoint selection uses the surface-macro referenced-energy MAE plus ten times the surface-macro force-component MAE on the validation set. For DPA, the validation referenced-energy prediction uses the predicted clean surface. For EquiformerV2, it uses the model's referenced-energy output directly. Within a test fold, compute total-energy MAE per configuration, force MAE per unconstrained Cartesian component, and adsorption-energy MAE per eligible endpoint. The DFT-clean and predicted-clean adsorption metrics reveal the effect of the clean-surface prediction on energy differences. See the [benchmark protocol](BASELINE_COMPARISON.md) for metric conventions.

| Fold | Train | Validation | Test |
|---|---:|---:|---:|
| 1 | 14,774 | 3,625 | 3,980 |
| 2 | 15,113 | 3,641 | 3,625 |
| 3 | 14,991 | 3,747 | 3,641 |
| 4 | 15,044 | 3,588 | 3,747 |
| 5 | 14,993 | 3,798 | 3,588 |
| 6 | 14,601 | 3,980 | 3,798 |

## Implementation

The [local and cross-state modules](../src/reaction_state_learning/model.py) consume [geometric features](../src/reaction_state_learning/features.py). The [EquiformerV2](../src/reaction_state_learning/online_model.py) and [DPA](../src/dpa_reaction/model.py) adapters define the prediction paths. The [cross-validation entry point](../src/cv_training/experiment.py) defines optimization, checkpoint selection, and metrics.
