{{ objname | escape | underline }}

.. currentmodule:: {{ module }}

Use `Knockout`_ to set expression to zero or `Overexpression`_ to set a
fixed level or a multiple of each gene's maximum. Both modes edit a copy
of ``adata.X`` and leave the original AnnData unchanged.

.. autofunction:: {{ objname }}

Select genes and cells
----------------------

Pass an AnnData object as ``adata`` and a list of gene identifiers as
``gene_list``. Each identifier is looked up in ``adata.var_names`` first.
If it is absent, the function looks for a unique match in
``adata.var["gene_symbol"]``. Use the feature ID if a symbol is ambiguous.

* ``target_obs_names`` selects cells by ID and takes precedence over ``filter_by``.
* ``filter_by`` selects cells matching all supplied ``adata.obs`` fields.
  Omit both arguments to start with all cells.
* ``perturb_percent`` samples eligible cells without replacement after any
  knockout filtering. Values in ``(0, 1]`` are fractions and values in
  ``(1, 100]`` are percentages. For example, ``0.5`` and ``50`` both select
  half the cells, rounded up. Both ``1`` and ``100`` select all eligible cells.
  The default ``None`` skips sampling. Set ``random_state`` to reproduce a sample.

The returned cell IDs identify the rows selected for assignment. A selected
cell can already have the requested value. Set ``verbose=False`` to suppress
the selection summary.

Knockout
--------

With ``mode="knockout"``, a cell qualifies by default if **any** target
exceeds the threshold in ``adata.X``. The function then sets **all** target
genes to zero in each selected cell. The automatic threshold depends on
``adata.n_vars``. With the default settings it is 0 below 1,000 features and
5 at 1,000 features or more. Pass a number to ``knockout_expr_threshold``
to set the threshold explicitly, or set ``knockout_only_expressed=False``
to skip the expression filter.

For example, select OL-WM cells in the aged hippocampal slice from the
:doc:`Igkc knockdown tutorial </notebooks/04_aging_ko>`.

.. code-block:: python

   from brainbeacon.pipeline.perturbation import apply_gene_perturbation

   ko, ko_cells = apply_gene_perturbation(
       adata_fov_OL,
       gene_list=["Igkc"],
       mode="knockout",
       filter_by={"slice": OLD_SLICE, "cell_type": "OL-WM"},
   )

Overexpression
--------------

With ``mode="overexpress"``, an explicit ``value`` sets every selected entry
to that level, even if the original expression was higher. For example, the
:doc:`Igkc overexpression tutorial </notebooks/04_aging_oe>` uses ``value=45``.

With ``value=None``, the function multiplies each target gene's maximum
across **all rows of the input** by ``multiplier`` (default 2). Every selected
cell receives the same value for that gene. In the
:doc:`glioma tutorial </notebooks/05_glioma>`, the maximum includes the
healthy reference and the GBM domain in ``subset``. Only GBM cells in the
region of interest receive the new *PTEN* value.

.. code-block:: python

   oe, oe_cells = apply_gene_perturbation(
       subset,
       gene_list=[TARGET_GENE],
       mode="overexpress",
       target_obs_names=subset.obs_names[roi],
       multiplier=5.0,
   )
