# Cell Label Transfer

`fit_label_transfer` fits a reusable bundle using one labeled reference and a mapping of named query datasets. `encode_label_transfer` takes that bundle and a full query slice and returns an AnnData with the Stage 2 embedding in `obsm["X_emb"]`. Use `predict_label_transfer` for the built-in distance-weighted cosine KNN, which writes predictions to `obs["label_pred"]` by default. The tutorials show how to use the embeddings with a custom readout.

## Transfer settings

Set these options in `stage2_config["label_transfer"]` when calling `fit_label_transfer`.

| Option | Purpose |
| --- | --- |
| `use_expr` | Add the expression residual branch. |
| `use_cls` | Enable the reference classification head. |
| `use_teacher` | Use query pseudo-labels for supervision. Requires `use_cls=True`. |
| `use_homo` | Use homology-group reconstruction. |
| `recon_scope` | Reconstruct the reference and queries (`"joint"`), the reference only (`"ref"`), or neither (`"none"`). |
| `expr_dim`, `expr_weight` | Set the expression branch dimension and its weight in the input fusion. |
| `source_ce_weight`, `teacher_weight`, `query_recon_weight` | Weight reference classification, query pseudo-label supervision, and query reconstruction. |

The four `use_*` flags default to `False`. With all four flags off, `fit_label_transfer` delegates to the original transfer pipeline. Pass `steps_per_dataset` directly to `fit_label_transfer` to control consecutive updates when a dataset is visited. The default is `1`. Values greater than `1` apply to the optional transfer training loop.

- [Within-species SN-to-ST annotation](../notebooks/03_within_species_sn_to_st_annotation.ipynb)
- [Cross-species SN-to-ST annotation](../notebooks/03_cross_species_sn_to_st_annotation.ipynb)
- [Cross-species ST-to-ST annotation](../notebooks/03_cross_species_st_to_st_annotation.ipynb)

```{eval-rst}
.. currentmodule:: brainbeacon.pipeline.cell_label_transfer

.. autosummary::
   :toctree: _autosummary

   fit_label_transfer
   encode_label_transfer
   predict_label_transfer
```
