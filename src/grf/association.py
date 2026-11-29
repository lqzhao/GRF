"""Associate observed points using ambiguity between distinct robot links."""
from __future__ import annotations

import torch
from pytorch3d.ops import knn_points


@torch.no_grad()
def associate_links(points: torch.Tensor, surface: torch.Tensor,
                    surface_links: torch.Tensor, max_distance: float = .055,
                    min_margin: float = .0015) -> torch.Tensor:
    """Return a link ID, or -1 for an invalid, distant, or ambiguous point.

    The runner-up is the nearest *other link*, not the second surface sample.
    Duplicating a mesh sample consequently cannot make its link ambiguous.
    """
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape [N,3]")
    if surface.ndim != 2 or surface.shape[1] != 3 or surface_links.shape != (len(surface),):
        raise ValueError("surface/link shapes disagree")
    if max_distance <= 0 or min_margin < 0:
        raise ValueError("Invalid association distance thresholds")
    labels = torch.full((len(points),), -1, device=points.device, dtype=torch.long)
    valid = torch.isfinite(points).all(1) & (points[:, 2] > 0)
    good_surface = torch.isfinite(surface).all(1) & (surface_links >= 0)
    links = torch.unique(surface_links[good_surface], sorted=True)
    if not valid.any() or not len(links):
        return labels
    observed = points[valid]
    distance = torch.stack([
        knn_points(observed[None], surface[good_surface & (surface_links == link)][None],
                   K=1).dists[0, :, 0].clamp_min(0).sqrt()
        for link in links], 1)
    best_distance, best_index = distance.min(1)
    if len(links) > 1:
        runner_up = distance.topk(2, dim=1, largest=False).values[:, 1]
    else:
        runner_up = torch.full_like(best_distance, float("inf"))
    accepted = ((best_distance <= max_distance)
                & (runner_up - best_distance >= min_margin))
    selected = links[best_index].clone()
    selected[~accepted] = -1
    labels[valid] = selected
    return labels
