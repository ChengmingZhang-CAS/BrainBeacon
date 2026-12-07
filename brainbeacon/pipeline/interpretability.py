"""Input attribution for frozen, deterministic BrainBeacon readouts.

Callers own token composition, gene identity, masks, pooling, spatial context,
background selection, and the scalar output being explained. These functions
never load checkpoints, change parameters, or choose biological labels.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

__all__ = [
    "load_frozen_model",
    "compose_token_embeddings",
    "forward_stage1_tokens",
    "forward_stage2_latent",
    "check_output_consistency",
    "molecular_token_components",
    "estimate_token_backgrounds",
    "build_token_baseline",
    "grouped_component_shapley",
    "plot_component_summary",
    "plot_component_detail",
    "integrated_gradients",
    "exact_shapley",
    "representation_score",
    "representation_geometry",
    "replacement_effects",
    "sample_weight_matched_sets",
    "gene_component_integrated_gradients",
    "fixed_class_support",
    "attribution_marker_tables",
    "cross_slice_gene_consistency",
    "conditional_gene_profiles",
    "matched_identity_markers",
    "summarize_marker_replacements",
    "plot_formal_components",
    "plot_formal_markers",
    "plot_identity_validation",
]


def load_frozen_model(model, checkpoint_path, device):
    """Strictly load an existing checkpoint, then freeze it in evaluation mode."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint), strict=True)
    return model.to(device).eval().requires_grad_(False)


def compose_token_embeddings(model, tokens, projected_esm):
    """Compose native molecular/rank embeddings; integer identities stay fixed.

    ``projected_esm`` is projected once by the caller, after any native
    homolog-mean/centering operations. These operations are not inferred here.
    """
    ids = tokens["real_indices"]
    x = model.embedding(ids, tokens["connect_comp"], tokens["rna_type"])
    if model.use_esm_emb:
        x = x + model._scale("esm") * projected_esm[ids]
    if model.neighbor_enhance:
        x = x + model._scale("dev") * model.neighbor_projection(tokens["neighbor_gene_dist"])
    if model.use_pos_emb:
        positions = model.pos[:ids.shape[1]].to(ids.device)
        x = x + model._scale("pos") * model.positional_embedding(positions)
    x = model.dropout(x)
    if not model.use_density_emb:
        x = x.clone()
        x[:, model.density_token_idx] = 0
    return x


def forward_stage1_tokens(model, embeddings, attention_mask, pooling_weights, output_layer="last"):
    """Encode continuous tokens and apply the caller's fixed native pooling."""
    hidden = model._encode_layers(embeddings, attention_mask, output_layer)
    return (hidden * pooling_weights.unsqueeze(-1)).sum(1)


class _FrozenLayerRecompute(torch.autograd.Function):
    """Memory-bounded first input derivative for deterministic frozen layers."""
    @staticmethod
    def forward(ctx, inputs, layer):
        if layer.training or any(p.requires_grad for p in layer.parameters()):
            raise ValueError("Layer recomputation requires frozen evaluation parameters.")
        ctx.layer = layer
        ctx.save_for_backward(inputs)
        return layer(inputs)

    @staticmethod
    def backward(ctx, grad_output):
        inputs, = ctx.saved_tensors
        with torch.enable_grad():
            current = inputs.detach().requires_grad_(True)
            output = ctx.layer(current)
            gradient = torch.autograd.grad(output, current, grad_outputs=grad_output)[0]
        return gradient, None


def forward_stage2_latent(model, stage1_embeddings, coordinates=None, *, recompute=False):
    """Native hidden-input encoder/latent path, without decoding expression."""
    if model.mask_type != "hidden" or model.training:
        raise ValueError("Expected an evaluation-mode hidden-input Stage2 model.")
    hidden = model.linear_bb(stage1_embeddings)
    if model.use_hidden_pe:
        if coordinates is None or model.embedder.inject_covariate or model.embedder.cat_pe:
            raise ValueError("Provide coordinates; covariate/concatenated PE needs its native task path.")
        hidden = hidden + model.pe_weight * model.embedder.pe_enc(coordinates)
    hidden = model.bb_norm(hidden)
    if recompute and hidden.requires_grad:
        for layer in model.encoder.layers:
            hidden = _FrozenLayerRecompute.apply(hidden, layer)
    else:
        hidden = model.encoder({"h": hidden})["hidden"]
    hidden = model.pre_latent_norm({"h": hidden})
    latent, _ = model.latent({"h": hidden})
    return latent


def check_output_consistency(actual, expected, *, atol=1e-4, rtol=1e-5):
    """Small forward check; do not equate numerical parity to biological validity."""
    actual = torch.as_tensor(actual).detach().cpu()
    expected = torch.as_tensor(expected).detach().cpu()
    if actual.shape != expected.shape or actual.numel() == 0:
        raise ValueError("Consistency check requires nonempty, equally shaped outputs.")
    finite = bool(torch.isfinite(actual).all() and torch.isfinite(expected).all())
    difference = actual - expected
    return dict(passed=finite and bool(torch.allclose(actual, expected, atol=atol, rtol=rtol)),
                shape=list(actual.shape), max_abs=float(difference.abs().max()),
                relative_l2=float(difference.norm() / expected.norm().clamp_min(1e-12)),
                atol=atol, rtol=rtol)


def molecular_token_components(model, tokens, projected_esm):
    """Continuous molecular components, with native coefficients, excluding rank.

    Base input flags must be enabled; model ablations with mean-bias fallbacks
    need their own native decomposition instead of silently using this one.
    """
    embedding = model.embedding
    if not all([embedding.use_gene_id_emb, embedding.use_homo_emb, embedding.use_rna_type_emb, model.use_esm_emb]):
        raise ValueError("This decomposition requires the enabled Base molecular inputs.")
    parts = dict(
        gid=model._scale("gid") * embedding.basic_embedding(tokens["real_indices"]),
        homo=model._scale("homo") * embedding.homo_connect_embedding(tokens["connect_comp"]),
        rna=model._scale("rna") * embedding.rna_type_embedding(tokens["rna_type"]),
        esm=model._scale("esm") * projected_esm[tokens["real_indices"]],
    )
    if model.neighbor_enhance:
        parts["dev"] = model._scale("dev") * model.neighbor_projection(tokens["neighbor_gene_dist"])
    return parts


@torch.no_grad()
def estimate_token_backgrounds(component_batches):
    """Unweighted valid-gene means by rank and globally, accumulated in batches.

    Each item is (component dict of B x L x D tensors, B x L valid-gene mask).
    The caller defines the background cells and excludes prefix/padding slots.
    Unobserved ranks fall back to the same population's global component mean.
    """
    sums, counts, names = {}, None, None
    n_cells = 0
    for parts, valid in component_batches:
        if not parts or valid.ndim != 2 or valid.dtype != torch.bool:
            raise ValueError("Expected molecular tensors and a boolean valid-gene mask.")
        if names is None:
            names = tuple(parts)
        if tuple(parts) != names:
            raise ValueError("Component names/order differ between background batches.")
        first = parts[names[0]]
        if first.ndim != 3 or first.shape[:2] != valid.shape or first.device != valid.device:
            raise ValueError("Background component and valid-gene mask shapes/devices differ.")
        length = first.shape[1]
        if counts is None:
            counts = torch.zeros(length, device=first.device, dtype=first.dtype)
            sums = {name: torch.zeros_like(value[0]) for name, value in parts.items()}
        elif length > len(counts):
            counts = F.pad(counts, (0, length - len(counts)))
            sums = {name: F.pad(value, (0, 0, 0, length - value.shape[0])) for name, value in sums.items()}
        counts[:length] += valid.sum(0)
        for name, value in parts.items():
            if value.shape != first.shape or value.device != first.device or value.dtype != first.dtype:
                raise ValueError("Background components must have matching shapes, devices and dtypes.")
            if not torch.isfinite(value).all():
                raise ValueError("Background components contain nonfinite values.")
            sums[name][:length] += value.masked_fill(~valid[:, :, None], 0).sum(0)
        n_cells += len(valid)
    if counts is None or not bool(counts.sum() > 0):
        raise ValueError("No valid gene tokens in the background population.")
    global_means = {name: value.sum(0) / counts.sum() for name, value in sums.items()}
    rank_means = {name: value / counts.clamp_min(1)[:, None] for name, value in sums.items()}
    for name in rank_means:
        rank_means[name][counts == 0] = global_means[name]
    return dict(rank=rank_means, global_mean=global_means, counts=counts, n_cells=n_cells)


def build_token_baseline(inputs, background_components, fixed_embedding, valid_gene_mask):
    """Replace only valid molecular gene positions; preserve rank/prefix/padding.

    Component backgrounds can be L x D (rank means) or D (global means).
    ``fixed_embedding`` supplies unchanged rank/other fixed additive inputs.
    """
    if inputs.ndim != 3 or inputs.shape[0] != 1 or valid_gene_mask.shape != inputs.shape[:2]:
        raise ValueError("Expected one focal cell and its matching valid-gene mask.")
    if valid_gene_mask.dtype != torch.bool or not background_components:
        raise ValueError("Expected a boolean mask and nonempty component backgrounds.")
    background = torch.zeros_like(inputs)
    for value in background_components.values():
        if value.ndim == 1 and value.shape[0] == inputs.shape[-1]:
            background = background + value[None, None, :]
        elif value.ndim == 2 and tuple(value.shape) == tuple(inputs.shape[1:]):
            background = background + value[None]
        else:
            raise ValueError("Component background must be D or L x D.")
    baseline = torch.where(valid_gene_mask[:, :, None], background + fixed_embedding, inputs)
    _check_inputs(inputs, baseline)
    return baseline


def _check_inputs(inputs: torch.Tensor, baseline: torch.Tensor) -> None:
    if inputs.ndim != 3 or inputs.shape[0] != 1 or inputs.shape != baseline.shape:
        raise ValueError("Expected matching (1, tokens, dimensions) input and baseline tensors.")
    if not inputs.is_floating_point() or not baseline.is_floating_point():
        raise ValueError("Attribution requires continuous floating-point inputs.")
    if inputs.device != baseline.device or inputs.dtype != baseline.dtype:
        raise ValueError("Input and baseline must have the same dtype and device.")
    if not torch.isfinite(inputs).all() or not torch.isfinite(baseline).all():
        raise ValueError("Input and baseline must be finite.")


def integrated_gradients(
    inputs: torch.Tensor,
    baseline: torch.Tensor,
    forward_score: Callable[[torch.Tensor], torch.Tensor],
    *,
    steps: int = 32,
    max_steps: int = 128,
    batch_size: int = 4,
    atol: float = 1e-4,
    rtol: float = 0.01,
) -> dict:
    """Integrate a scalar readout using adaptive Gauss-Legendre quadrature.

    ``forward_score`` returns one finite scalar per interpolation point, shape
    ``(batch,)``. Any reference direction or target class must be held fixed by
    the caller. The first axis batches interpolation points of ONE focal cell;
    it must not change its spatial context. A readout must not couple those
    batch entries (for example through training-mode batch normalization).

    Completeness failure is returned explicitly rather than silently excluded.
    Returned attributions and average gradients are detached. Parameter grads
    are not accumulated; model parameters should already be frozen/evaluated.
    """
    _check_inputs(inputs, baseline)
    if steps < 1 or max_steps < steps or batch_size < 1 or atol < 0 or rtol < 0:
        raise ValueError("Invalid integration steps, batch size, or tolerance.")
    if torch.is_inference_mode_enabled():
        raise ValueError("IG requires autograd; leave torch.inference_mode() first.")
    x, b = inputs.detach(), baseline.detach()

    def score(xx):
        value = forward_score(xx)
        if value.shape != (len(xx),) or not torch.isfinite(value).all():
            raise ValueError("forward_score must return a finite tensor of shape (batch,).")
        return value

    with torch.no_grad():
        delta = float(score(x)[0] - score(b)[0])
    n = steps
    history = []
    with torch.enable_grad():
        while True:
            nodes, weights = np.polynomial.legendre.leggauss(n)
            nodes, weights = (nodes + 1) / 2, weights / 2
            average = torch.zeros_like(x)
            for start in range(0, n, batch_size):
                alpha = torch.as_tensor(nodes[start : start + batch_size], device=x.device, dtype=x.dtype)
                weight = torch.as_tensor(weights[start : start + batch_size], device=x.device, dtype=x.dtype)
                xx = (b + alpha[:, None, None] * (x - b)).detach().requires_grad_(True)
                gradient = torch.autograd.grad(score(xx).sum(), xx)[0]
                average += (gradient * weight[:, None, None]).sum(0, keepdim=True)
            attribution = ((x - b) * average).detach()
            token_scores = attribution.sum(-1)[0]
            if not torch.isfinite(attribution).all():
                raise ValueError("Nonfinite integrated gradients.")
            # Match the established task's CPU/NumPy reduction for completeness
            # reporting. Torch and NumPy may sum float32 tokens in a different
            # order, changing the reported residual by a few ULPs.
            total = float(token_scores.cpu().numpy().sum())
            error = abs(total - delta)
            tolerance = atol + rtol * abs(delta)
            history.append(dict(steps=n, delta=delta, total=total, error=error, tolerance=tolerance))
            if error <= tolerance or n >= max_steps:
                break
            n = min(2 * n, max_steps)
    return dict(
        attributions=attribution,
        token_scores=token_scores,
        average_gradients=average.detach(),
        pass_completeness=error <= tolerance,
        history=history,
    )


def exact_shapley(values: Mapping[int, float], names: Sequence[str]) -> dict:
    """Exact grouped Shapley values for a complete bitmask-indexed game.

    Bit j identifies ``names[j]``. Values may be any finite scalar output or
    task metric; no gradient is required. ``interaction`` is the unweighted
    average conditional second difference, NOT a retraining or causal effect.
    """
    names = list(names)
    m = len(names)
    if not m or len(set(names)) != m or any(not isinstance(name, str) for name in names):
        raise ValueError("Component names must be nonempty, distinct strings.")
    if set(values) != set(range(2**m)) or not all(math.isfinite(float(v)) for v in values.values()):
        raise ValueError("Provide every coalition exactly once, using finite scalar values.")
    phi = {}
    for j, name in enumerate(names):
        phi[name] = sum(
            math.factorial(bin(s).count("1"))
            * math.factorial(m - bin(s).count("1") - 1)
            / math.factorial(m)
            * (values[s | 1 << j] - values[s])
            for s in range(2**m)
            if not s & (1 << j)
        )
    error = abs(sum(phi.values()) - (values[2**m - 1] - values[0]))
    if error > 1e-6:
        raise ValueError("Shapley efficiency failed.")
    interactions = {}
    for i in range(m):
        for j in range(i + 1, m):
            terms = [
                values[s | 1 << i | 1 << j] - values[s | 1 << i] - values[s | 1 << j] + values[s]
                for s in range(2**m)
                if not s & (1 << i | 1 << j)
            ]
            interactions[names[i] + " + " + names[j]] = float(np.mean(terms))
    return dict(shapley=phi, interaction=interactions, efficiency_error=error)


@torch.no_grad()
def grouped_component_shapley(inputs, real_components, background_components,
                              valid_gene_mask, forward_score, *, expected_baseline=None):
    """Exact component replacement game with one fixed focal-cell context.

    Component tensors already contain their native coefficients. Only valid
    molecular positions are replaced; all other additive inputs stay in X.
    The callback returns one scalar per independent focal input, never refits.
    """
    names = list(real_components)
    if not names or set(names) != set(background_components):
        raise ValueError("Real/background groups must be nonempty and identical.")
    if valid_gene_mask.shape != inputs.shape[:2] or valid_gene_mask.dtype != torch.bool:
        raise ValueError("Provide the focal cell's valid-gene mask.")
    _check_inputs(inputs, inputs)
    deltas = []
    for name in names:
        real = real_components[name]
        if real.shape != inputs.shape:
            raise ValueError("Real component groups must match the input tensor.")
        bg = background_components[name]
        if bg.ndim == 1 and bg.shape[0] == inputs.shape[-1]:
            bg = bg[None, None]
        elif bg.ndim == 2 and tuple(bg.shape) == tuple(inputs.shape[1:]):
            bg = bg[None]
        else:
            raise ValueError("Background group must have shape D or L x D.")
        deltas.append((real - bg).masked_fill(~valid_gene_mask[:, :, None], 0))
    values = {}
    baseline_check = None
    for mask in range(2 ** len(names)):
        changed = inputs.clone()
        for j, delta in enumerate(deltas):
            if not mask & (1 << j):
                changed = changed - delta
        if not torch.equal(changed[~valid_gene_mask], inputs[~valid_gene_mask]):
            raise ValueError("A coalition changed a fixed prefix or padding input.")
        if mask == 0 and expected_baseline is not None:
            baseline_check = check_output_consistency(changed, expected_baseline)
            if not baseline_check['passed']:
                raise ValueError("All-background coalition differs from the declared baseline.")
        score = forward_score(changed)
        if tuple(score.shape) != (1,) or not bool(torch.isfinite(score).all()):
            raise ValueError("Coalition callback must return one finite scalar.")
        values[mask] = float(score[0])
    result = exact_shapley(values, names)
    result.update(values=values, baseline_input_check=baseline_check,
                  fixed_non_gene_positions_preserved=True)
    return result


def representation_score(
    representations: torch.Tensor,
    reference: torch.Tensor,
    *,
    mode: str = "signature",
) -> torch.Tensor:
    """Reduce embeddings using a fixed detached native reference.

    ``signature`` matches the currently public SIGnature SCimilarity wrapper:
    ``sum(abs(reference * representation))``. There is no norm denominator.
    This avoids signed cancellation between coordinate products, but ignores
    coordinate sign reversals; retain cosine/L2 diagnostics for those changes.

    ``projection`` retains the previous signed, native-norm-normalized target.
    Neither target trains or changes the underlying encoder. Reference weights
    are always detached, even if the supplied reference requires gradients.
    """
    if reference.ndim != 2 or reference.shape[0] != 1 or representations.ndim != 2:
        raise ValueError("Expected an embedding batch and a single (1, dimensions) reference.")
    if representations.shape[1] != reference.shape[1]:
        raise ValueError("Representation dimensions do not match.")
    if mode not in {"signature", "projection"}:
        raise ValueError("Unknown representation score mode.")
    fixed = reference.detach()
    if mode == "signature":
        return torch.sum(torch.abs(fixed * representations), dim=-1)
    return (representations * (fixed / fixed.square().sum().clamp_min(1e-12))).sum(-1)


def representation_geometry(representations: torch.Tensor, reference: torch.Tensor) -> dict:
    """Detached projection, cosine similarity, and relative L2 to one fixed z0.

    Projection uses the fixed reference norm, not the changing output norm.
    A projection can exceed one; a signed projection drop can be negative.
    """
    if reference.ndim != 2 or reference.shape[0] != 1 or representations.ndim != 2:
        raise ValueError("Expected a representation batch and a single (1, dimensions) reference.")
    if representations.shape[1] != reference.shape[1]:
        raise ValueError("Representation dimensions do not match.")
    denominator = reference.square().sum().clamp_min(1e-12)
    values = dict(
        projection=(representations * reference).sum(-1) / denominator,
        cosine=F.cosine_similarity(representations, reference, dim=-1),
        relative_l2=(representations - reference).norm(dim=-1) / reference.norm().clamp_min(1e-12),
    )
    if not all(torch.isfinite(value).all() for value in values.values()):
        raise ValueError("Nonfinite representation geometry.")
    return {name: value.detach().cpu().numpy() for name, value in values.items()}


def sample_weight_matched_sets(positions, pooling_weights, target_positions, *, rng,
                               repeats=10, n_rank_bins=5, max_attempts=4096,
                               total_weight_rtol=0.05, distribution_rtol=0.20):
    """Sample null token sets without consulting model outcomes.

    Match set size, native rank-bin counts, total pooling mass and sorted weight
    distribution. Overlap with the target is allowed. Poor null diversity is
    returned explicitly; neither target effects nor random effects select sets.
    """
    positions = np.asarray(positions, dtype=int)
    target = np.asarray(target_positions, dtype=int)
    weights = np.asarray(pooling_weights, dtype=float)
    if (positions.ndim != 1 or target.ndim != 1 or weights.ndim != 1 or
        not len(target) or len(set(positions)) != len(positions) or
        len(set(target)) != len(target) or not np.all(np.diff(positions)>0) or
        not set(target).issubset(set(positions)) or np.any(positions<0) or
        np.any(positions>=len(weights)) or not np.isfinite(weights[positions]).all() or
        np.any(weights[positions]<0) or min(repeats,n_rank_bins,max_attempts)<1 or
        min(total_weight_rtol,distribution_rtol)<0):
        raise ValueError('Invalid weight-matched sampling inputs.')
    bins = np.arange(len(positions))*min(n_rank_bins,len(positions))//len(positions)
    pools = {int(j):positions[bins==j] for j in np.unique(bins)}
    strata = dict(zip(positions.tolist(),bins.tolist()))
    counts = {j:sum(strata[int(p)]==j for p in target) for j in pools}
    target_sorted = np.sort(weights[target]); mass=float(target_sorted.sum())
    if mass<=0: raise ValueError('Target pooling mass must be positive.')
    selected, errors, attempts = [], [], 0
    while len(selected)<repeats and attempts<max_attempts:
        attempts += 1
        candidate = np.concatenate([rng.choice(pool,size=counts[j],replace=False) for j,pool in pools.items()]).astype(int)
        current = np.sort(weights[candidate])
        total_error = abs(float(current.sum())-mass)/mass
        distribution_error = float(np.abs(current-target_sorted).sum())/mass
        if total_error<=total_weight_rtol and distribution_error<=distribution_rtol:
            selected.append(candidate)
            errors.append(dict(total_weight_relative_error=total_error,
                               sorted_weight_relative_l1=distribution_error))
    distinct = len(set(tuple(sorted(p.tolist())) for p in selected))
    overlaps = [len(set(p)&set(target))/len(target) for p in selected]
    median_overlap = float(np.median(overlaps)) if overlaps else None
    qc = dict(attempts=attempts,accepted=len(selected),requested=repeats,distinct_sets=distinct,
              median_IG_overlap=median_overlap,target_pooling_mass=mass,
              total_weight_rtol=total_weight_rtol,distribution_rtol=distribution_rtol,
              n_rank_bins=len(pools),maximum_attempts=max_attempts,
              usable=bool(len(selected)==repeats and distinct>=3 and median_overlap<=0.8),
              criteria='Full requested controls, >=3 distinct sets, median IG overlap <=0.8.',
              balance=errors)
    return selected, qc


def replacement_effects(
    inputs: torch.Tensor,
    baseline: torch.Tensor,
    forward_representation: Callable[[torch.Tensor], torch.Tensor],
    position_sets: Sequence[Sequence[int]],
    *,
    reference: torch.Tensor | None = None,
    batch_size: int = 8,
    score_mode: str | None = None,
) -> list[dict]:
    """Replace specified token vectors, retaining all other inputs unchanged.

    Selection/ranking and matched-control construction belong to the task.
    This measures continuous token-input reliance, not expression knockouts.
    Passing the already computed native reference avoids another forward call.
    """
    _check_inputs(inputs, baseline)
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    sets = []
    for positions in position_sets:
        raw = np.asarray(positions)
        if raw.ndim != 1 or (raw.size and not np.issubdtype(raw.dtype, np.integer)):
            raise ValueError("Replacement positions must be one-dimensional integer indices.")
        pick = raw.astype(int)
        if len(set(pick.tolist())) != len(pick) or np.any(pick < 0) or np.any(pick >= inputs.shape[1]):
            raise ValueError("Replacement positions must be distinct, in-range token indices.")
        sets.append(pick)
    result = []
    with torch.no_grad():
        z0 = forward_representation(inputs).detach() if reference is None else reference.detach()
        for start in range(0, len(sets), batch_size):
            subset = sets[start : start + batch_size]
            xx = inputs.expand(len(subset), -1, -1).clone()
            for j, pick in enumerate(subset):
                xx[j, pick] = baseline[0, pick]
            zz = forward_representation(xx)
            geometry = representation_geometry(zz, z0)
            if score_mode is not None:
                native_score = float(representation_score(z0, z0, mode=score_mode)[0])
                changed_scores = representation_score(zz, z0, mode=score_mode)
            for j, pick in enumerate(subset):
                result.append(dict(
                    projection_drop=1 - float(geometry["projection"][j]),
                    cosine_distance=1 - float(geometry["cosine"][j]),
                    relative_l2=float(geometry["relative_l2"][j]),
                    positions=pick.tolist(),
                ))
                if score_mode is not None:
                    changed_score = float(changed_scores[j])
                    result[-1].update(
                        score_before=native_score,
                        score_after=changed_score,
                        score_drop=native_score - changed_score,
                        score_relative_drop=(native_score - changed_score) / native_score
                        if abs(native_score) > 1e-12 else None,
                    )
    return result


def gene_component_integrated_gradients(ig_result, real_components, background_components,
                                        valid_gene_mask):
    """Split one IG path by additive molecular inputs; no new integration.

    This is a linear decomposition of (X-B)*average_gradient, not separate
    component paths or causal interactions. Every changing input must appear.
    """
    gradient = ig_result['average_gradients']
    if set(real_components) != set(background_components) or not real_components:
        raise ValueError('Real/background component names must match.')
    if valid_gene_mask.shape != gradient.shape[:2] or valid_gene_mask.dtype != torch.bool:
        raise ValueError('Valid-gene mask differs from IG input.')
    rows = {}
    for name, real in real_components.items():
        if real.shape != gradient.shape:
            raise ValueError('Component dimensions differ from IG input.')
        bg = background_components[name]
        if bg.ndim == 1: bg = bg[None, None, :]
        elif bg.ndim == 2: bg = bg[None, :, :]
        elif bg.shape != real.shape: raise ValueError('Invalid component background.')
        rows[name] = ((real-bg)*gradient).masked_fill(~valid_gene_mask[:, :, None],0).sum(-1)[0].detach()
    total = sum(rows.values())
    expected = ig_result['token_scores']
    difference = (total-expected).abs()
    error = float(difference.max())
    invalid_attributions=ig_result['attributions'].masked_select(~valid_gene_mask[:,:,None].expand_as(gradient))
    fixed_preserved=bool((invalid_attributions==0).all())
    passed = fixed_preserved and bool(torch.allclose(total,expected,atol=1e-4,rtol=1e-4))
    return dict(token_scores_by_component=rows,reconstruction_error=error,passed=passed,
                fixed_non_gene_positions_preserved=fixed_preserved,
                integration_passed=bool(ig_result['pass_completeness']))


def fixed_class_support(representations, reference, class_mask):
    """Differentiable class-mean cosine contrast with a fixed reference bank.

    An auxiliary readout, explicitly NOT the discrete native weighted kNN.
    The caller fixes class membership before interpolation, excludes self,
    and reports native kNN outcomes separately.
    """
    if representations.ndim != 2 or reference.ndim != 2 or representations.shape[1]!=reference.shape[1]:
        raise ValueError('Expected compatible embedding matrices.')
    mask=torch.as_tensor(class_mask,device=representations.device,dtype=torch.bool)
    if mask.shape!=(len(reference),) or not bool(mask.any()) or not bool((~mask).any()):
        raise ValueError('Both explained class and comparison class must be present.')
    ref=F.normalize(reference.detach().to(representations),dim=-1)
    direction=ref[mask].mean(0)-ref[~mask].mean(0)
    return F.normalize(representations,dim=-1)@direction


def _validate_gene_summary_input(frame):
    """Reject ambiguous mixed objectives, failed IG, or nonunique gene rows."""
    if 'objective' in frame and frame.objective.nunique(dropna=False)!=1:
        raise ValueError('Summarize one attribution objective at a time.')
    if 'pass_completeness' in frame and not frame.pass_completeness.eq(True).all():
        raise ValueError('Failed or missing IG completeness: report exclusions before summarizing.')
    key='gene_id' if 'gene_id' in frame else 'token_id' if 'token_id' in frame else 'gene_symbol'
    if frame[key].isna().any() or frame[key].astype(str).str.strip().eq('').any():
        raise ValueError('Missing gene identity in attribution records.')
    if frame.duplicated(['slice_id','background','cell_id',key]).any():
        raise ValueError('Repeated gene identity within a cell/background; do not merge runs/objectives.')
    if not np.isfinite(frame.absolute_ig.to_numpy()).all():
        raise ValueError('Nonfinite gene attribution.')


def attribution_marker_tables(gene_table, panels, type_mapping):
    """External marker correspondence, conditional on valid input tokens.

    No top-K display selection; no p-values. Unmapped labels and missing
    markers remain explicitly unevaluable, not zero. Panels are supplied by
    callers with provenance/species filters; this function never fetches them.
    """
    import pandas as pd
    from sklearn.metrics import roc_auc_score
    frame=gene_table.copy()
    required={'slice_id','background','cell_id','cell_type','gene_symbol','absolute_ig'}
    if not required.issubset(frame): raise ValueError('Missing gene attribution columns: '+str(required-set(frame)))
    if frame.empty: raise ValueError('Empty attribution table.')
    _validate_gene_summary_input(frame)
    keys=['slice_id','background','cell_id','cell_type']
    frame['gene_symbol']=frame.gene_symbol.astype(str)
    frame['symbol_key']=frame.gene_symbol.str.casefold()
    frame['ig_percentile']=frame.groupby(keys).absolute_ig.rank(method='average')
    count=frame.groupby(keys).absolute_ig.transform('size')
    frame['ig_percentile']=(frame.ig_percentile-1)/(count-1).replace(0,np.nan)
    normalized={k:set(str(v).casefold() for v in vs) for k,vs in panels.items()}
    rows=[]
    for key,g in frame.groupby(keys,sort=True):
        row=dict(zip(keys,key)); category=type_mapping.get(str(key[-1]))
        marker=normalized.get(category,set())
        hits=g.symbol_key.isin(marker)
        eligible=category in normalized and bool(hits.any()) and bool((~hits).any())
        row.update(panel=category,input_genes=len(g),input_marker_genes=int(hits.sum()),
                   denominator_scope='Cells with valid gene attribution records; reconcile with sampled-cell QC.',
                   eligible=eligible,marker_auroc=float(roc_auc_score(hits,g.absolute_ig)) if eligible else np.nan,
                   reason='evaluated' if eligible else ('unmapped_type' if category not in normalized else 'no_marker_or_no_nonmarker'))
        if 'pooling_weight' in g:
            row['pooling_marker_auroc']=float(roc_auc_score(hits,g.pooling_weight)) if eligible else np.nan
        rows.append(row)
    cells=pd.DataFrame(rows)
    summary=cells.groupby(['slice_id','background','cell_type'],dropna=False).agg(
        sampled_cells=('cell_id','nunique'),eligible_cells=('eligible','sum'),
        median_marker_auroc=('marker_auroc','median')).reset_index()
    pairs=[]
    for (sl,bg),g in frame.groupby(['slice_id','background']):
        selected=set()
        for typ,part in g.groupby('cell_type'):
            selected.update(set(part.symbol_key)&normalized.get(type_mapping.get(str(typ)),set()))
        for (typ,symbol),part in g[g.symbol_key.isin(selected)].groupby(['cell_type','symbol_key']):
            n=g[g.cell_type==typ].cell_id.nunique()
            pairs.append(dict(slice_id=sl,background=bg,cell_type=typ,gene_symbol=part.gene_symbol.iloc[0],
                symbol_key=symbol,median_ig_percentile=part.ig_percentile.median(),
                observed_cells=part.cell_id.nunique(),sampled_cells=n,input_coverage=part.cell_id.nunique()/n,
                is_corresponding_marker=symbol in normalized.get(type_mapping.get(str(typ)),set())))
    return dict(cell_scores=cells,dotplot=pd.DataFrame(pairs),summary=summary,
                coverage=cells[['slice_id','background','cell_id','cell_type','panel','input_genes','input_marker_genes','eligible','reason']])


def cross_slice_gene_consistency(gene_table, min_coverage=0.5, min_cells=2):
    """Descriptive cross-slice rank agreement, joined by actual gene identity.

    Minimum two cells is a pilot computability check, not a biological power
    claim. Unobserved genes stay absent; common-gene counts accompany ranks.
    """
    import pandas as pd
    from itertools import combinations
    from scipy.stats import spearmanr
    frame=gene_table.copy()
    gene_key='gene_id' if 'gene_id' in frame else 'token_id'
    if gene_key not in frame: raise ValueError('Actual gene_id or token_id required.')
    _validate_gene_summary_input(frame)
    if not 0<min_coverage<=1 or min_cells<2: raise ValueError('Invalid consistency thresholds.')
    keys=['slice_id','background','cell_type','cell_id']
    frame['percentile']=frame.groupby(keys).absolute_ig.rank(method='average')
    counts=frame.groupby(keys).absolute_ig.transform('size')
    frame['percentile']=(frame.percentile-1)/(counts-1).replace(0,np.nan)
    profiles={}; sizes={}
    for key,g in frame.groupby(['background','cell_type','slice_id']):
        n=g.cell_id.nunique();sizes[key]=n
        p=g.groupby(gene_key).agg(value=('percentile','median'),present=('cell_id','nunique'))
        profiles[key]=p[p.present>=np.ceil(n*min_coverage)].value
    rows=[]
    for (bg,typ),g in frame.groupby(['background','cell_type']):
        for a,b in combinations(sorted(g.slice_id.unique()),2):
            ka,kb=(bg,typ,a),(bg,typ,b)
            x,y=profiles[ka].align(profiles[kb],join='inner'); finite=x.notna()&y.notna();x,y=x[finite],y[finite]
            ok=min(sizes[ka],sizes[kb])>=min_cells and len(x)>=3 and x.nunique()>1 and y.nunique()>1
            rows.append(dict(background=bg,cell_type=typ,slice_a=a,slice_b=b,cells_a=sizes[ka],cells_b=sizes[kb],
                             common_genes=len(x),min_coverage=min_coverage,eligible=ok,
                             spearman=float(spearmanr(x,y).statistic) if ok else np.nan))
    return pd.DataFrame(rows)


def conditional_gene_profiles(gene_table):
    """Conditional absolute-IG ranks and observed-token coverage, never impute zero.

    Callers report failed/zero-token cells separately. Coverage denominator is
    the number of cells with complete, nonempty attribution in that type.
    """
    frame = gene_table.copy()
    _validate_gene_summary_input(frame)
    keys = ['slice_id','background','cell_type','cell_id']
    count = frame.groupby(keys).absolute_ig.transform('size')
    frame['percentile'] = (frame.groupby(keys).absolute_ig.rank(method='average')-1)/(count-1).replace(0,np.nan)
    result = frame.groupby(['slice_id','background','cell_type','gene_id','gene_symbol']).agg(
        median_ig_percentile=('percentile','median'), observed_cells=('cell_id','nunique'),
        mean_absolute=('absolute_ig','mean')).reset_index()
    counts = frame.groupby(['slice_id','background','cell_type']).cell_id.nunique()
    result['eligible_cells'] = [counts.loc[tuple(row)] for row in result[['slice_id','background','cell_type']].to_numpy()]
    result['input_coverage'] = result.observed_cells/result.eligible_cells
    if result.duplicated(['slice_id','background','cell_type','gene_symbol']).any():
        raise ValueError('Multiple gene IDs share a displayed symbol; require explicit mapping.')
    return result


def matched_identity_markers(gene_table, panels, *, percentile_tolerance=.1):
    """Signed class-support IG of external markers versus input-matched genes.

    Match relative token-position and pooling-weight percentiles, without IG.
    Exclude predicted/rival shared markers; do not exclude wrong predictions.
    Hungarian assignment maximizes valid pairs, then minimizes input distance.
    """
    import pandas as pd
    from scipy.optimize import linear_sum_assignment
    from scipy.stats import rankdata
    from sklearn.metrics import roc_auc_score
    frame = gene_table.copy()
    _validate_gene_summary_input(frame)
    cells, pairs = [], []
    for key,g in frame.groupby(['slice_id','background','cell_id'], sort=True):
        g = g.copy()
        if g.predicted_class.nunique()!=1 or g.rival_class.nunique()!=1:
            raise ValueError('Identity classes must remain fixed within each IG case.')
        positive, negative = str(g.predicted_class.iloc[0]), str(g.rival_class.iloc[0])
        for column in ['ig','token_position','pooling_weight']:
            g[column+'_percentile'] = (rankdata(g[column])-1)/max(len(g)-1,1)
        for panel,lookup in panels.items():
            p = {s.casefold() for s in lookup.get(positive,[])}
            n = {s.casefold() for s in lookup.get(negative,[])}
            symbols = g.gene_symbol.astype(str).str.casefold()
            marker = symbols.isin(p-n)
            rival_marker = symbols.isin(n-p)
            m, c = g[marker], g[~marker & ~rival_marker]
            base = dict(zip(['slice_id','background','cell_id'],key))
            base.update(panel=panel,prediction=positive,rival=negative,cell_type=str(g.cell_type.iloc[0]),
                        input_genes=len(g),marker_genes=len(m))
            gap = []
            if len(m) and len(c):
                columns = ['token_position_percentile','pooling_weight_percentile']
                distance = np.abs(m[columns].to_numpy()[:,None,:]-c[columns].to_numpy()[None,:,:])
                valid = (distance<=percentile_tolerance+1e-12).all(2)
                cost = np.concatenate([np.where(valid,distance.sum(2),1e6),
                                       np.full((len(m),len(m)),1000.)],axis=1)
                aa,bb = linear_sum_assignment(cost)
                for a,b in zip(aa,bb):
                    if b>=len(c) or not valid[a,b]: continue
                    x,y = m.iloc[a],c.iloc[b]
                    value = 100*(x.ig_percentile-y.ig_percentile);gap.append(value)
                    pairs.append(dict(**base,marker=x.gene_symbol,control=y.gene_symbol,gap=value,
                                      rank_gap=distance[a,b,0],pool_gap=distance[a,b,1]))
            cells.append(dict(**base,matched_pairs=len(gap),matched_gap=float(np.mean(gap)) if gap else np.nan,
                marker_auc=float(roc_auc_score(marker,g.ig)) if 0<len(m)<len(g) else np.nan))
    return pd.DataFrame(cells),pd.DataFrame(pairs)


def summarize_marker_replacements(replacements, *, norm_tolerance=.20):
    """Paired per-cell effects and input-only displacement sensitivity.

    All rows and eligibility remain visible. Norm matching filters the same
    already-generated controls, never on output effects. Unordered token sets
    count once when assessing diversity.
    """
    import pandas as pd
    rows = []
    keys = ['slice_id','cell_id','panel','dose']
    if replacements.empty: return pd.DataFrame()
    if replacements.duplicated(keys+['group','repeat']).any():
        raise ValueError('Duplicate replacement runs.')
    for key,g in replacements.groupby(keys,sort=True):
        target = g[g.group=='target'];control = g[g.group=='matched_random']
        if len(target)!=1: raise ValueError('Exactly one target replacement is required.')
        a = target.iloc[0]
        base = dict(zip(keys,key));base.update(cell_type=a.cell_type,prediction=a.prediction,rival=a.rival,
            usable=bool(a.usable),controls=len(control),target_support_drop=a.support_drop,
            target_label_change=float(a.prediction_changed))
        if a.usable and len(control)!=int(a.requested_controls):
            raise ValueError('Usable replacement lacks its requested controls.')
        base.update(random_support_drop=control.support_drop.mean(),
                    excess_support=a.support_drop-control.support_drop.mean(),
                    random_label_change=control.prediction_changed.mean())
        norm_ok = False;close = control.iloc[:0]
        if a.weighted_input_l2>0:
            close = control[(control.weighted_input_l2/a.weighted_input_l2-1).abs()<=norm_tolerance]
            unique = {tuple(sorted(int(x) for x in s.split(';'))) for s in close.token_positions}
            norm_ok = bool(a.usable and len(close)>=5 and len(unique)>=3)
        base.update(norm_usable=norm_ok,norm_controls=len(close),
                    norm_excess=a.support_drop-close.support_drop.mean() if norm_ok else np.nan,
                    norm_random_label_change=close.prediction_changed.mean() if norm_ok else np.nan)
        rows.append(base)
    return pd.DataFrame(rows)


def _save_attribution_figure(fig, prefix):
    from pathlib import Path
    import matplotlib.pyplot as plt
    paths = [Path(str(prefix)+'.pdf'),Path(str(prefix)+'.png')]
    for path in paths: fig.savefig(path,dpi=200,bbox_inches='tight',facecolor='white')
    plt.close(fig)
    return [str(p) for p in paths]


def plot_formal_components(summary, output_prefix, *, type_order, component_order, component_labels):
    """Paired slices on the same 0-100% scale; all native types retained."""
    import matplotlib.pyplot as plt
    slices = list(summary.slice_id.unique())
    with plt.rc_context({'font.size':8,'pdf.fonttype':42,'ps.fonttype':42,'font.family':'DejaVu Sans'}):
        fig,axes = plt.subplots(1,len(slices),figsize=(3.7*len(slices),5.5),squeeze=False)
        for ax,sl in zip(axes[0],slices):
            t = summary[(summary.slice_id==sl)&(summary.background=='zero')]
            matrix = t[t.scope=='cell_type'].pivot(index='cell_type',columns='component',values='mean_absolute_share').reindex(index=type_order,columns=component_order)
            overall = t[t.scope=='cell_weighted'].set_index('component').reindex(component_order).mean_absolute_share
            values = np.vstack([overall.to_numpy(),matrix.to_numpy()])*100
            im=ax.imshow(values,cmap='Blues',vmin=0,vmax=100,aspect='auto')
            ax.set_yticks(range(len(type_order)+1),['All cells']+list(type_order))
            ax.set_xticks(range(len(component_order)),[component_labels[c] for c in component_order],rotation=30,ha='right')
            ax.tick_params(length=0);ax.axhline(.5,color='white',lw=2)
            for i in range(len(values)):
                for j in range(values.shape[1]):
                    value=values[i,j]
                    ax.text(j,i,f'{value:.1f}' if np.isfinite(value) else 'NA',ha='center',va='center',fontsize=7,
                            color='white' if value>55 else '#203040')
            ax.set_title(sl.replace('spatial_8months-control-','').replace('.AUD_TEA_VIS.242.unexpand',''),pad=12)
        fig.subplots_adjust(left=.14,right=.87,bottom=.24,top=.83,wspace=.65)
        cax=fig.add_axes([.90,.29,.018,.43]);fig.colorbar(im,cax=cax,label='Mean absolute Shapley share (%)')
        fig.suptitle('Molecular component dependence',y=.97,fontsize=11)
        fig.text(.5,.02,'Zero background; all-cells row uses full-slice type proportions.',ha='center',fontsize=7)
        return _save_attribution_figure(fig,output_prefix)


def plot_formal_markers(profiles, marker_columns, output_prefix, *, type_order, associated_groups=None):
    """Color is conditional IG percentile; area is token coverage, not expression."""
    import matplotlib.pyplot as plt
    slices=list(profiles.slice_id.unique());columns=list(marker_columns)
    with plt.rc_context({'font.size':8,'pdf.fonttype':42,'ps.fonttype':42,'font.family':'DejaVu Sans'}):
        fig,axes=plt.subplots(len(slices),1,figsize=(max(9,len(columns)*.25),3.4*len(slices)),squeeze=False)
        for ax,sl in zip(axes[:,0],slices):
            t=profiles[profiles.slice_id==sl].set_index(['cell_type','gene_symbol'])
            for j,(owner,gene) in enumerate(columns):
                for i,typ in enumerate(type_order):
                    if (typ,gene) not in t.index: continue
                    r=t.loc[(typ,gene)]
                    ax.scatter(j,i,s=150*r.input_coverage,c=[100*r.median_ig_percentile],cmap='Blues',vmin=0,vmax=100,
                               edgecolors='black' if typ in (associated_groups or {}).get(owner,[owner]) else 'none',linewidths=.6)
            ax.set_yticks(range(len(type_order)),type_order);ax.set_ylim(len(type_order)-.5,-.7)
            ax.set_xlim(-.6,max(len(columns)-.4,.6));ax.set_xticks(range(len(columns)),[g for _,g in columns],rotation=90)
            last=None
            for j,(owner,_) in enumerate(columns):
                if owner!=last:
                    ax.axvline(j-.5,color='#dddddd',lw=.6);last=owner
            for owner in dict.fromkeys(owner for owner,_ in columns):
                positions=[j for j,(typ,_) in enumerate(columns) if typ==owner]
                ax.text(np.mean(positions),1.04,owner,transform=ax.get_xaxis_transform(),ha='center',va='bottom',fontsize=7)
            ax.set_title(sl,loc='left',pad=24);ax.tick_params(length=0)
            ax.spines[['top','right']].set_visible(False)
            if not columns: ax.text(.5,.5,'No markers meet the fixed coverage rule',transform=ax.transAxes,ha='center')
        fig.subplots_adjust(left=.10,right=.90,top=.86,bottom=.18,hspace=.70)
        from matplotlib.cm import ScalarMappable
        from matplotlib.colors import Normalize
        cax=fig.add_axes([.93,.34,.012,.32]);bar=fig.colorbar(ScalarMappable(norm=Normalize(0,100),cmap='Blues'),cax=cax,label='Conditional |IG| percentile')
        if associated_groups and bar.solids is not None:bar.solids.set_rasterized(False)
        fig.suptitle('External markers and gene attribution',fontsize=11)
        fig.text(.10,.035,'Dot area: input-token coverage. Outline: catalogue-associated type; shared markers may repeat.',fontsize=7)
        return _save_attribution_figure(fig,output_prefix)


def plot_identity_validation(marker_cells, replacement_cells, output_prefix):
    """Descriptive identity-support attribution and actual kNN replacement effects."""
    import matplotlib.pyplot as plt
    slices=list(dict.fromkeys(list(marker_cells.slice_id.unique())+list(replacement_cells.slice_id.unique())))
    colors=['#377FA8','#B77C48','#579875','#8D71A1']
    with plt.rc_context({'font.size':8,'pdf.fonttype':42,'ps.fonttype':42,'font.family':'DejaVu Sans'}):
        fig,axes=plt.subplots(2,2,figsize=(8.4,7.2));fig.subplots_adjust(left=.12,right=.96,bottom=.13,top=.88,hspace=.60,wspace=.48)
        for i,sl in enumerate(slices):
            m=marker_cells[(marker_cells.slice_id==sl)&(marker_cells.panel=='full')]
            r=replacement_cells[(replacement_cells.slice_id==sl)&(replacement_cells.panel=='full')&replacement_cells.dose.eq(1)&replacement_cells.usable]
            for ax,vals in [(axes[0,0],m.matched_gap.dropna()),(axes[0,1],r.excess_support.dropna())]:
                if len(vals):
                    bp=ax.boxplot(vals,positions=[i],widths=.5,patch_artist=True,showfliers=True,
                                  flierprops={'marker':'.','markersize':1,'alpha':.2})
                    bp['boxes'][0].set_facecolor(colors[i%len(colors)]);bp['boxes'][0].set_alpha(.7)
            axes[1,0].bar(i-.17,r.target_label_change.mean(),width=.3,color=colors[i%len(colors)],label='Markers' if i==0 else None)
            axes[1,0].bar(i+.17,r.random_label_change.mean(),width=.3,color='#BAC4CB',label='Matched random' if i==0 else None)
            n=r[r.norm_usable]
            if len(n):
                axes[1,1].plot([0,1],[(n.excess_support>0).mean(),(n.norm_excess>0).mean()],marker='o',lw=1.2,color=colors[i%len(colors)],label=f'Slice {i+1}')
        for ax in axes.flat: ax.spines[['top','right']].set_visible(False)
        for ax in axes[0]:ax.axhline(0,color='#aaaaaa',lw=.7,ls='--');ax.set_xticks(range(len(slices)),[f'Slice {i+1}' for i in range(len(slices))])
        axes[0,0].set_title('A  External-marker IG');axes[0,0].set_ylabel('Matched signed-IG percentile gap')
        axes[0,1].set_title('B  Marker replacement');axes[0,1].set_ylabel('Support drop minus matched random')
        axes[1,0].set_title('C  Native kNN label changes');axes[1,0].set_ylim(0,1);axes[1,0].set_ylabel('Fraction of eligible cells')
        axes[1,0].set_xticks(range(len(slices)),[f'Slice {i+1}' for i in range(len(slices))]);axes[1,0].legend(frameon=False,fontsize=7)
        axes[1,1].set_title('D  Input-displacement control');axes[1,1].set_xticks([0,1],['Primary','Norm matched']);axes[1,1].set_ylim(0,1)
        axes[1,1].set_ylabel('Fraction with excess support drop > 0');axes[1,1].legend(frameon=False,fontsize=7)
        fig.suptitle('Gene dependence and model identity support',fontsize=11)
        fig.text(.08,.035,'Fixed model, native contexts and cross-slice reference. Cell-level descriptions; label change is not accuracy loss.',fontsize=7)
        return _save_attribution_figure(fig,output_prefix)


def plot_component_summary(summary, output_prefix, *, title="Component attribution",
                           component_order=None, component_labels=None, overall_scope="cell_weighted",
                           share_vmax=None):
    """Overall bars and cell-type heatmaps on a common, linear percent scale.

    Reads the existing summary-table schema. No model execution or statistical
    significance is implied. Absolute shares are normalized per cell first.
    """
    from pathlib import Path
    import matplotlib.pyplot as plt
    summary = summary.copy()
    if summary['slice_id'].nunique() != 1:
        raise ValueError("Plot slices separately; do not silently pool them.")
    components = list(component_order or sorted(summary['component'].unique()))
    labels = component_labels or {name: name for name in components}
    backgrounds = [b for b in ['rank', 'global'] if b in set(summary['background'])]
    if len(backgrounds) != 2:
        raise ValueError("This comparison expects both rank and global backgrounds.")
    cell_types = sorted(summary.loc[summary['scope'] == 'cell_type', 'cell_type'].unique())
    matrices = []
    for background in backgrounds:
        frame = summary[(summary['scope'] == 'cell_type') & (summary['background'] == background)]
        matrix = frame.pivot(index='cell_type', columns='component', values='mean_absolute_share').reindex(index=cell_types, columns=components)
        if matrix.isna().any().any():
            raise ValueError("Incomplete cell-type/component summary.")
        matrices.append(matrix.to_numpy() * 100)
    vmax = max(10., np.ceil(max(v.max() for v in matrices) / 10) * 10)
    if share_vmax is not None:
        if share_vmax < max(v.max() for v in matrices):
            raise ValueError("Shared color maximum would clip an observed attribution share.")
        vmax = float(share_vmax)
    style = {'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.titlesize': 11,
             'axes.labelsize': 10, 'pdf.fonttype': 42, 'ps.fonttype': 42}
    with plt.rc_context(style):
        fig = plt.figure(figsize=(13.6, max(6.4, .37 * len(cell_types) + 1.7)))
        grid = fig.add_gridspec(1, 3, width_ratios=[1.04, 1, 1], left=.105, right=.935,
                               bottom=.20, top=.80, wspace=.40)
        axes = [fig.add_subplot(grid[0, i]) for i in range(3)]
        colors = ['#3274A1', '#D88936']
        y = np.arange(len(components))
        for j, background in enumerate(backgrounds):
            frame = summary[(summary['scope'] == overall_scope) & (summary['background'] == background)]
            frame = frame.set_index('component').reindex(components)
            if frame['mean_absolute_share'].isna().any():
                raise ValueError("Missing overall summary.")
            values = frame['mean_absolute_share'].to_numpy() * 100
            yy = y + (j - .5) * .30
            axes[0].barh(yy, values, height=.27, color=colors[j], label=f'{background.capitalize()} background')
            for pos, value in zip(yy, values):
                axes[0].text(value + .7, pos, f'{value:.1f}', va='center', fontsize=9)
        axes[0].set_yticks(y, [labels[name].replace('\n', ' ') for name in components])
        axes[0].invert_yaxis();axes[0].set_xlim(0, vmax + 5)
        axes[0].set_xlabel('Mean absolute attribution share (%)')
        axes[0].set_title('Overall: slice-composition weighted' if overall_scope == 'cell_weighted' else 'Overall: cell types equally weighted', pad=15)
        axes[0].spines[['top', 'right']].set_visible(False)
        axes[0].grid(axis='x', color='#ECEFF2', linewidth=.7);axes[0].set_axisbelow(True)
        for i, (background, matrix) in enumerate(zip(backgrounds, matrices), start=1):
            ax = axes[i]
            image = ax.imshow(matrix, vmin=0, vmax=vmax, cmap='Blues', aspect='auto')
            ax.set_xticks(np.arange(len(components)), [labels[name] for name in components], rotation=35, ha='right')
            ax.set_yticks(np.arange(len(cell_types)), cell_types)
            ax.set_title(f'By cell type: {background} background', pad=15)
            ax.tick_params(axis='both', length=0)
            for row in range(len(cell_types)):
                for col in range(len(components)):
                    ax.text(col, row, f'{matrix[row,col]:.1f}', ha='center', va='center', fontsize=9,
                            color='white' if matrix[row,col] > .58 * vmax else '#202A35')
            for spine in ax.spines.values():spine.set_visible(False)
        cax = fig.add_axes([.951, .27, .012, .49])
        fig.colorbar(image, cax=cax, label='Mean absolute attribution share (%)')
        for letter, ax in zip('ABC', axes):
            ax.text(-.10, 1.09, letter, transform=ax.transAxes, weight='bold', fontsize=15)
        handles, legend_labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, legend_labels, loc='upper center', bbox_to_anchor=(.51,.925), ncol=2, frameon=False)
        fig.suptitle(title, y=.985, fontsize=13)
        per_type = summary[(summary['scope'] == 'cell_type') & (summary['background'] == backgrounds[0]) & (summary['component'] == components[0])]
        counts = sorted(set(per_type['sampled_cells'].astype(int)))
        sample_note = f'n = {counts[0]} cells per type' if len(counts) == 1 else f'n = {min(counts)}-{max(counts)} cells per type'
        fig.text(.5, .045, f'{sample_note}; one section. Shares are within the {len(components)} tested molecular groups, not task-performance contributions.', ha='center', fontsize=9, color='#4B5563')
        prefix = Path(output_prefix)
        files = [Path(str(prefix) + '.pdf'), Path(str(prefix) + '.png')]
        for path in files:fig.savefig(path, dpi=220, bbox_inches='tight', facecolor='white')
        plt.close(fig)
    return [str(path) for path in files]


def plot_component_detail(contributions, component, output_prefix, *, title=None):
    """Show every sampled cell for a small component, with explicit linear scales."""
    from pathlib import Path
    import matplotlib.pyplot as plt
    data = contributions[contributions['component'] == component].copy()
    if data.empty or data['slice_id'].nunique() != 1:
        raise ValueError("Provide one nonempty slice/component.")
    cell_types = sorted(data['cell_type'].unique())
    style = {'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.titlesize': 11,
             'pdf.fonttype': 42, 'ps.fonttype': 42}
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 2, figsize=(10.2, max(5.5, .36 * len(cell_types) + 1.5)), sharey=True)
        colors = ['#3274A1', '#D88936']
        for j, background in enumerate(['rank', 'global']):
            for row, cell_type in enumerate(cell_types):
                subset = data[(data['background'] == background) & (data['cell_type'] == cell_type)].sort_values('cell_id')
                if subset.empty:raise ValueError("Missing background/type in component detail.")
                positions = row + (j - .5) * .24 + np.linspace(-.055, .055, len(subset))
                for ax, column, scale in [(axes[0], 'absolute_share', 100), (axes[1], 'shapley', 1)]:
                    values = subset[column].to_numpy() * scale
                    ax.scatter(values, positions, s=19, color=colors[j], alpha=.72,
                               edgecolors='none', label=f'{background.capitalize()} background' if row == 0 else None)
                    ax.scatter([values.mean()], [row + (j - .5) * .24], marker='|', s=110, color=colors[j], linewidths=2)
        axes[0].set_yticks(np.arange(len(cell_types)), cell_types);axes[0].invert_yaxis()
        axes[0].set_xlim(left=0);axes[0].set_xlabel('Absolute attribution share (%)')
        axes[0].set_title('Relative strength (linear zoom)')
        axes[1].axvline(0, color='#9CA3AF', linewidth=.8, zorder=0)
        axes[1].set_xlabel('Signed Shapley contribution (score units)')
        axes[1].set_title('Direction and individual-cell variation')
        for letter, ax in zip('AB', axes):
            ax.text(-.10, 1.04, letter, transform=ax.transAxes, weight='bold', fontsize=14)
            ax.spines[['top', 'right']].set_visible(False)
            ax.grid(axis='x', color='#ECEFF2', linewidth=.7);ax.set_axisbelow(True)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.52,.93), ncol=2, frameon=False)
        fig.suptitle(title or component, y=.99, fontsize=13)
        fig.text(.5,.025,'Dots: individual sampled cells; vertical ticks: type means. Neighbor inputs, density and position remain fixed.',ha='center',fontsize=9,color='#4B5563')
        fig.subplots_adjust(left=.12,right=.98,top=.82,bottom=.13,wspace=.24)
        prefix = Path(output_prefix)
        files = [Path(str(prefix) + '.pdf'), Path(str(prefix) + '.png')]
        for path in files:fig.savefig(path,dpi=220,bbox_inches='tight',facecolor='white')
        plt.close(fig)
    return [str(path) for path in files]
