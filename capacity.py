r"""Equilibrium capacity of the IDM car-following model (theory check).

For identical vehicles at equal speed $v$ the IDM acceleration is zero at the
equilibrium gap
$$s_e(v)=\frac{s_0+vT}{\sqrt{1-(v/v_0)^4}},$$
so the flow of one lane is $q(v)=v/(L+s_e(v))$ and its capacity is
$\max_v q(v)$. Inverting $q(v)$ for $T$ gives the headway that would carry an
observed (flow, speed) pair; that value is a diagnostic, not a calibration.
"""
import numpy as np

SECONDS_PER_HOUR = 3600.0
SEARCH_POINTS = 200_000  # numerical grid for the capacity search


def equilibrium_gap(v, v0, time_headway, min_gap):
    v = np.asarray(v, dtype=float)
    return (min_gap + v * time_headway) / np.sqrt(1.0 - (v / v0) ** 4)


def lane_flow(v, v0, time_headway, min_gap, length):
    """Equilibrium flow of one lane in veh/h at speed v (m/s)."""
    v = np.asarray(v, dtype=float)
    return v / (length + equilibrium_gap(v, v0, time_headway, min_gap)) * SECONDS_PER_HOUR


def lane_capacity(vehicle):
    """Return (capacity in veh/h, speed in m/s) for a vehicle template."""
    v0 = vehicle.desired_speed
    speeds = np.linspace(v0 / SEARCH_POINTS, v0 * (1 - 1e-6), SEARCH_POINTS)
    flows = lane_flow(speeds, v0, vehicle.time_headway, vehicle.min_gap, vehicle.length)
    best = int(np.argmax(flows))
    return float(flows[best]), float(speeds[best])


def implied_time_headway(flow_per_lane, v, vehicle):
    """Time headway T that makes (flow_per_lane veh/h, v m/s) an IDM equilibrium."""
    v0 = vehicle.desired_speed
    if flow_per_lane <= 0 or not 0 < v < v0:
        return float("nan")
    gap = v / (flow_per_lane / SECONDS_PER_HOUR) - vehicle.length
    headway = (gap * np.sqrt(1.0 - (v / v0) ** 4) - vehicle.min_gap) / v
    return float(headway) if headway > 0 else float("nan")
