# In silico Perturbation

Use `apply_gene_perturbation` to edit gene expression in a copy of an AnnData object. It returns the edited copy and the selected cell IDs. To estimate the model response, compare BrainBeacon embeddings from the original and edited inputs using the same fitted model.

```{eval-rst}
.. currentmodule:: brainbeacon.pipeline.perturbation

.. autosummary::
   :toctree: _autosummary
   :template: autosummary/apply_gene_perturbation.rst

   apply_gene_perturbation
```

## Choose a perturbation

| Goal | Settings | Effect on selected cells |
| --- | --- | --- |
| [Knock down *Igkc*](../notebooks/04_aging_ko.ipynb) | `mode="knockout"` | Set each target gene to zero. By default, at least one target must exceed the expression threshold for a cell to qualify. |
| [Set *Igkc* to a fixed level](../notebooks/04_aging_oe.ipynb) | `mode="overexpress", value=45` | Set the target to 45 in every selected cell. An explicit `value` takes precedence over `multiplier`. |
| [Overexpress *PTEN* in a glioma ROI](../notebooks/05_glioma.ipynb) | `mode="overexpress", multiplier=5` | Set the target to five times its maximum across **all cells in the input**, including cells outside the ROI. |

## Select cells

Pass cell IDs in `target_obs_names` or use `filter_by` to match columns in `adata.obs`. Explicit IDs take precedence. If you omit both, all cells are candidates. Use `perturb_percent` to sample eligible cells after any knockout filtering.
