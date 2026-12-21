# train_stage2_on_multi_adata

```{py:function} brainbeacon.pipeline.cell_embedding.train_stage2_on_multi_adata(dataset_info_list, gene_dict_path, stage1_ckpt_path, stage2_ckpt_path=None, output_dir=None, output_prefix="brainbeacon", stage1_config=None, stage2_config=None, num_global_epochs=100, per_dataset_epochs=50, shuffle_each_epoch=True, use_single_slice=False, stage1_mode="memory", fit_only=True, device=None, seed=42, deterministic=True, save_model=True, save_all_epochs=False)
```

Fine-tune Stage 2 by visiting each dataset in turn. With `save_model=True`, the checkpoint from each fit initializes the next fit.

- Each item in `dataset_info_list` needs `data_name`, `species`, and `assay`, plus either an in-memory `adata` or both `data_dir` and `adata_name`.
- Supply `gene_dict_path`, `stage1_ckpt_path`, and `output_dir`. Use `stage2_ckpt_path` to provide the initial Stage 2 checkpoint.
- `num_global_epochs` sets the number of passes over the dataset list. `per_dataset_epochs` sets the number of Stage 2 fit epochs per visit. `shuffle_each_epoch` controls whether the order changes between passes.
- With `fit_only=True`, each visit runs Stage 2 fitting without producing final embeddings for the dataset.
- With model saving enabled, the function returns the final checkpoint path under `output_dir/checkpoints/`. Use `save_all_epochs=True` to retain a checkpoint for each visit.

See the [multi-dataset fine-tuning tutorial](../notebooks/02_multi_dataset_finetuning.ipynb) for an example.
