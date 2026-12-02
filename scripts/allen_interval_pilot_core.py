"""Simpson windows and projected interval residual."""
import torch
from src.physics_equations_v1 import equation_residual


def interval_windows(t, c):
    """Derive balanced widths/valid centers without consuming any new RNG."""
    if c['interval_nodes'] != 5 or c['pde'] != 'allen_cahn':
        raise ValueError('pilot is Allen-Cahn with Simpson5 only')
    widths = torch.as_tensor(c['interval_half_widths'], dtype=t.dtype, device=t.device)
    wi = torch.arange(len(t), device=t.device) % len(widths)
    h = widths[wi]
    total = c['time_upper']
    fraction = (t - c['time_lower']) / (c['time_upper'] - c['time_lower'])
    center = h + (total - 2 * h) * fraction
    return center, h, wi


def joint_interval_residual(model, x, t, coords, scale, offset, c):
    """Resolved Fourier RATE residual, dimensionless by training scale / T.

    Both endpoint and RHS terms depend on this same trainable model. No frozen
    future field, intermediate reference label, or AD time target is supplied.
    """
    center, h, _ = interval_windows(t, c)
    nodes = torch.linspace(-1, 1, 5, dtype=t.dtype, device=t.device)
    query = center[:, None] + h[:, None] * nodes
    u = model(x.repeat_interleave(5, dim=0), query.reshape(-1), coords)
    u = u.reshape(len(x), 5, -1) * scale + offset[:, None, None]
    rhs = -equation_residual(u, torch.zeros_like(u), c)
    quadrature = torch.tensor([1, 4, 2, 4, 1], dtype=u.dtype, device=u.device) / 12
    average_rhs = (rhs * quadrature[None, :, None]).sum(1)
    endpoint_rate = torch.fft.rfft((u[:, -1] - u[:, 0]) / (2 * h[:, None]), norm='forward')
    endpoint_rate = endpoint_rate[..., :c['resolved_max_mode'] + 1]
    return (endpoint_rate - average_rhs) * (c['time_upper'] / scale)
