import numpy as np
import torch
from scipy import ndimage


def _component_drop_mask(target: torch.Tensor, class_count: int, rng=None) -> torch.Tensor:
    """Return a mask containing foreground components selected for dropping."""
    rng = np.random if rng is None else rng
    spatial_shape = target.shape[2:]
    drop = torch.zeros((target.shape[0], 1, *spatial_shape), dtype=torch.bool, device=target.device)

    for batch_index in range(target.shape[0]):
        for class_index in range(class_count):
            class_mask = target[batch_index, class_index].detach().cpu().numpy() > 0.5
            component_map, component_count = ndimage.label(
                class_mask, structure=ndimage.generate_binary_structure(class_mask.ndim, 1)
            )
            if component_count < 2:
                continue

            component_ids = np.arange(1, component_count + 1)
            kept_component = rng.choice(component_ids)
            candidates = component_ids[component_ids != kept_component]
            dropped = candidates[rng.random(candidates.size) < 0.5]
            if dropped.size:
                drop[batch_index, 0] |= torch.from_numpy(
                    np.isin(component_map, dropped)
                ).to(device=target.device)

    return drop


def _multiclass_component_drop_mask(target: torch.Tensor, class_count: int, rng=None) -> torch.Tensor:
    """Return a drop mask while keeping at least one component of every class."""
    rng = np.random if rng is None else rng
    spatial_shape = target.shape[2:]
    drop = torch.zeros((target.shape[0], 1, *spatial_shape), dtype=torch.bool, device=target.device)

    for batch_index in range(target.shape[0]):
        label_map = target[batch_index, 0].detach().cpu().numpy()
        for class_index in range(1, class_count + 1):
            component_map, component_count = ndimage.label(
                label_map == class_index,
                structure=ndimage.generate_binary_structure(label_map.ndim, 1),
            )
            if component_count < 2:
                continue

            component_ids = np.arange(1, component_count + 1)
            kept_component = rng.choice(component_ids)
            candidates = component_ids[component_ids != kept_component]
            dropped = candidates[rng.random(candidates.size) < 0.5]
            if dropped.size:
                drop[batch_index, 0] |= torch.from_numpy(
                    np.isin(component_map, dropped)
                ).to(device=target.device)

    #print("Dropped " + str(drop.sum().item()) + " of " + str(target.numel()) + " components")

    return drop