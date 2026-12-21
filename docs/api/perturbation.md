# In silico Perturbation

## Edit gene expression

`apply_gene_perturbation` takes an AnnData and a list of genes, preferably using the identifiers in `adata.var_names`. Select cells by `target_obs_names` or by matching fields in `adata.obs` with `filter_by`. Explicit cell IDs take precedence when both are supplied. `perturb_percent` can subsample the eligible cells.

In `"knockout"` mode, selected expression values are set to zero. By default, a cell is eligible if at least one target gene exceeds the expression threshold. The automatic threshold uses the number of features in the input matrix. In `"overexpress"` mode, the function sets each target gene to `value` if supplied, or to that gene's maximum value in the input times `multiplier`.

The function returns a copy with edited `.X` and the selected cell IDs. To measure changes in the model's representations, run BrainBeacon on the original and edited inputs and compare the embeddings as shown in the tutorials.

- [Virtual Igkc knockdown](../notebooks/04_aging_ko.ipynb)
- [Virtual Igkc overexpression](../notebooks/04_aging_oe.ipynb)

## Add donor cells to a spatial niche

`inject_cells_into_niche` takes target and donor AnnData objects. Use `target_filter`, `donor_filter`, and `n_inject` to choose the niche and donor cells. It assigns the selected donors coordinates near target cells and returns a combined AnnData with annotations that identify the added cells.

```{eval-rst}
.. currentmodule:: brainbeacon.pipeline.perturbation

.. autosummary::
   :toctree: _autosummary

   apply_gene_perturbation
   inject_cells_into_niche
```
