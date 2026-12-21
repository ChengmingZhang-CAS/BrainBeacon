# Cell Embedding

Use `run_brainbeacon_pipeline` to generate cell embeddings from one AnnData object or `.h5ad` file. It runs Stage 1 and Stage 2 and returns an AnnData with the final embeddings in `obsm["X_emb"]`. Set `do_fit=False` to use the pretrained model without fine-tuning. The default Stage 1 execution mode is `"memory"`. Use `"disk"` to write intermediate token files.

Use [`train_stage2_on_multi_adata`](train_stage2_on_multi_adata.md) to fine-tune Stage 2 across multiple datasets. Set the number of passes over all datasets with `num_global_epochs` and the number of fit epochs per dataset in each pass with `per_dataset_epochs`. With model saving enabled, the function returns the final checkpoint path.

- [Cell embeddings](../notebooks/02_cell_embeddings.ipynb)
- [Multi-dataset fine-tuning](../notebooks/02_multi_dataset_finetuning.ipynb)

```{eval-rst}
.. currentmodule:: brainbeacon.pipeline.cell_embedding

.. autosummary::
   :toctree: _autosummary

   run_brainbeacon_pipeline
```

```{toctree}
:hidden:

train_stage2_on_multi_adata
```
