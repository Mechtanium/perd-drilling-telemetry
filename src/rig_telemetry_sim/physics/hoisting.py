"""Vertical, quasi-static string-feed and axial mechanics.

This subsystem deliberately models only a vertical string with no wall contact,
torque-and-drag, heave, vibration, buckling, or drilling-induced hole growth.
It consumes a bounded effective surface string-feed coordinate, while literal
travelling-block elevation and travel are owned by ``rig.RigState``. The
unified rig supplies its speed, acceleration, braking, and travel envelope as
explicit boundary limits; this module never invents a second block state.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
import math

from .._validation import is_finite_real
from ..config import AxialMechanicsConfig, FluidConfig
from ..models import ControlIntent, DrillStringAssembly, PhysicalState


# Numerical guards, deliberately distinct from the configured external-state
# comparison tolerance. They protect floating-point allocation/comparison only.
_NUMERICAL_LENGTH_TOLERANCE_M = 1.0e-9
_NUMERICAL_POSITION_TOLERANCE_M = 1.0e-12
_NUMERICAL_FORCE_TOLERANCE_N = 1.0e-9
_STANDARD_GRAVITY_M_PER_S2 = 9.80665


@dataclass(frozen=True)
class SuspendedStringProperties:
    """Integrated axial properties of represented string currently in the well."""

    air_weight_n: float
    buoyed_weight_n: float
    bha_buoyed_weight_n: float
    axial_stiffness_n_per_m: float


@dataclass(frozen=True)
class HoistingUpdate:
    """One deterministic quasi-static hoisting/contact result."""

    string_feed_position_m: float
    string_feed_velocity_m_per_s: float
    bit_depth_m: float
    bit_bottom_clearance_m: float
    on_bottom: bool
    suspended_buoyed_weight_n: float
    available_bha_buoyed_weight_n: float
    axial_stiffness_n_per_m: float
    axial_compression_m: float
    hookload_n: float
    weight_on_bit_n: float
    hoist_limit_active: bool


def surface_hookload_n(
    string_hookload_n: float,
    axial_config: AxialMechanicsConfig,
) -> float:
    """Compose a load-cell-facing hookload from modeled string and rig mass.

    The vertical/soft-string solver continues to own ``string_hookload_n`` and
    its force balance with WOB.  A rig load cell can also carry the travelling
    assembly below its measurement reference, so the observation seam adds
    only that explicitly configured physical weight.  A zero configured mass
    preserves the historical string-only signal exactly.
    """

    if not is_finite_real(string_hookload_n) or string_hookload_n < 0.0:
        raise ValueError("string_hookload_n must be finite and non-negative")
    if not isinstance(axial_config, AxialMechanicsConfig):
        raise ValueError("axial_config must be an AxialMechanicsConfig")
    return (
        string_hookload_n
        + axial_config.surface_suspended_assembly_mass_kg * _STANDARD_GRAVITY_M_PER_S2
    )


def buoyancy_factor(
    fluid_density_kg_per_m3: float,
    steel_density_kg_per_m3: float,
) -> float:
    """Return the vertical immersed-string buoyancy factor ``1 - rho_f/rho_s``.

    The Phase 5 model assumes a fully fluid-exposed/open steel tubular with
    equal internal and external drilling-fluid density. It therefore applies
    the standard field buoyancy-factor treatment to published in-air assembly
    weight. Differential pressure, trapped fluid, and variable density with
    depth are deliberately excluded.
    """

    if not is_finite_real(fluid_density_kg_per_m3) or fluid_density_kg_per_m3 <= 0.0:
        raise ValueError("fluid_density_kg_per_m3 must be finite and positive")
    if not is_finite_real(steel_density_kg_per_m3) or steel_density_kg_per_m3 <= 0.0:
        raise ValueError("steel_density_kg_per_m3 must be finite and positive")
    factor = 1.0 - fluid_density_kg_per_m3 / steel_density_kg_per_m3
    if factor < 0.0:
        raise ValueError("Fluid density cannot exceed steel density in Phase 5")
    return factor


def suspended_string_properties(
    assembly: DrillStringAssembly,
    *,
    suspended_length_m: float,
    fluid_config: FluidConfig,
    axial_config: AxialMechanicsConfig,
) -> SuspendedStringProperties:
    """Integrate vertical string air/buoyed weight and series axial stiffness.

    Components are consumed from the bit upward. Published adjusted/assembly
    weight determines gravity load, while nominal body annular area determines
    the deliberately simple elastic ``sum(L/(E*A))`` compliance.
    """

    if not is_finite_real(suspended_length_m) or suspended_length_m < 0.0:
        raise ValueError("suspended_length_m must be finite and non-negative")
    if (
        suspended_length_m
        > assembly.available_length_m + _NUMERICAL_LENGTH_TOLERANCE_M
    ):
        raise ValueError(
            "Bit depth exceeds the represented drillstring assembly length"
        )

    factor = buoyancy_factor(
        fluid_config.density_kg_per_m3,
        axial_config.steel_density_kg_per_m3,
    )
    # Derived prefix sums preserve the bit-up partial-component mechanics
    # while avoiding a complete component scan at every physics tick.
    resolved_length_m = min(suspended_length_m, assembly.available_length_m)
    component_index = bisect_left(assembly.component_bottoms_m, resolved_length_m)
    component = assembly.components_from_bit[component_index]
    prior_length_m = (
        0.0
        if component_index == 0
        else assembly.component_bottoms_m[component_index - 1]
    )
    partial_length_m = resolved_length_m - prior_length_m
    air_weight_n = (
        assembly.prefix_air_weight_n[component_index]
        + component.air_linear_weight_n_per_m * partial_length_m
    )
    bha_air_weight_n = assembly.prefix_bha_air_weight_n[component_index]
    if component.is_bha_weight:
        bha_air_weight_n += component.air_linear_weight_n_per_m * partial_length_m
    compliance_area_inverse_m = (
        assembly.prefix_axial_compliance_area_inverse_m2_m[component_index]
        + partial_length_m / component.axial_area_m2
    )
    compliance_m_per_n = (
        compliance_area_inverse_m / axial_config.steel_youngs_modulus_pa
    )
    axial_stiffness_n_per_m = (
        0.0 if compliance_m_per_n == 0.0 else 1.0 / compliance_m_per_n
    )
    return SuspendedStringProperties(
        air_weight_n=air_weight_n,
        buoyed_weight_n=air_weight_n * factor,
        bha_buoyed_weight_n=bha_air_weight_n * factor,
        axial_stiffness_n_per_m=axial_stiffness_n_per_m,
    )


def validate_axial_state(
    state: PhysicalState,
    axial_config: AxialMechanicsConfig,
) -> None:
    """Reject contradictory Phase 5 contact facts at a plant boundary.

    Contact itself is geometric: feed must reach hole depth. The configured
    tolerance is only for accepting external/serialized floating-point state,
    never for snapping an off-bottom bit to bottom.
    """

    if state.string_support_mode not in {"hook", "slips", "surface"}:
        raise ValueError(
            "Physical state string_support_mode must be hook, slips, or surface"
        )
    for name, value in (
        ("bit_depth_m", state.bit_depth_m),
        ("hole_depth_m", state.hole_depth_m),
        ("string_feed_position_m", state.string_feed_position_m),
        ("bit_bottom_clearance_m", state.bit_bottom_clearance_m),
        ("suspended_buoyed_weight_n", state.suspended_buoyed_weight_n),
        ("available_bha_buoyed_weight_n", state.available_bha_buoyed_weight_n),
        ("axial_stiffness_n_per_m", state.axial_stiffness_n_per_m),
        ("axial_compression_m", state.axial_compression_m),
        ("hookload_n", state.hookload_n),
        ("weight_on_bit_n", state.weight_on_bit_n),
    ):
        if not is_finite_real(value) or value < 0.0:
            raise ValueError(f"Physical state {name} must be finite and non-negative")

    tolerance_m = axial_config.axial_state_tolerance_m
    force_tolerance_n = max(
        _NUMERICAL_FORCE_TOLERANCE_N,
        2.0e-11
        * max(
            state.suspended_buoyed_weight_n,
            state.available_bha_buoyed_weight_n,
            state.hookload_n,
            state.weight_on_bit_n,
        ),
    )
    if state.bit_depth_m > state.hole_depth_m + tolerance_m:
        raise ValueError("Physical state bit_depth_m cannot exceed hole_depth_m")
    expected_clearance_m = max(state.hole_depth_m - state.bit_depth_m, 0.0)
    if not math.isclose(
        state.bit_bottom_clearance_m,
        expected_clearance_m,
        abs_tol=tolerance_m,
    ):
        raise ValueError(
            "Physical state bit_bottom_clearance_m contradicts bit/hole depth"
        )
    if state.string_support_mode == "surface":
        if (
            state.bit_depth_m > tolerance_m
            or state.string_feed_position_m > tolerance_m
            or state.suspended_buoyed_weight_n > force_tolerance_n
            or state.hookload_n > force_tolerance_n
            or state.weight_on_bit_n > force_tolerance_n
            or state.axial_compression_m > tolerance_m
        ):
            raise ValueError("Surface/no-string state retains deployed string load")
        return
    if state.string_support_mode == "slips":
        # The lower string is mechanically stationary on slips. The existing
        # reduced-order axial solver still supplies its submerged-string
        # properties, but its hook reaction and WOB cannot be attributed to a
        # top drive that is disconnected/repositioning above the slips.
        if state.on_bottom:
            raise ValueError("Slips-supported string cannot be drilling on bottom")
        if (
            abs(state.hookload_n) > force_tolerance_n
            or abs(state.weight_on_bit_n) > force_tolerance_n
            or abs(state.axial_compression_m) > tolerance_m
        ):
            raise ValueError("Slips-supported state has hook load, WOB, or compression")
        if not math.isclose(
            state.string_feed_position_m,
            state.bit_depth_m,
            abs_tol=tolerance_m,
        ):
            raise ValueError("Slips-supported state has contradictory feed geometry")
        return
    if state.on_bottom:
        if (
            abs(state.bit_depth_m - state.hole_depth_m) > tolerance_m
            or state.bit_bottom_clearance_m > tolerance_m
            or state.string_feed_position_m < state.hole_depth_m - tolerance_m
        ):
            raise ValueError("Physical state on_bottom contact facts are contradictory")
        expected_compression_m = max(
            state.string_feed_position_m - state.bit_depth_m,
            0.0,
        )
        if not math.isclose(
            state.axial_compression_m,
            expected_compression_m,
            abs_tol=tolerance_m,
        ):
            raise ValueError(
                "Physical state on_bottom axial compression contradicts feed position"
            )
        if state.weight_on_bit_n > state.available_bha_buoyed_weight_n + force_tolerance_n:
            raise ValueError("Physical state WOB exceeds the represented BHA limit")
        if (
            state.available_bha_buoyed_weight_n
            > state.suspended_buoyed_weight_n + force_tolerance_n
        ):
            raise ValueError("Physical state BHA weight exceeds suspended string weight")
        expected_wob_n = state.axial_stiffness_n_per_m * state.axial_compression_m
        if not state.torque_drag_applied and not math.isclose(
            state.weight_on_bit_n,
            expected_wob_n,
            abs_tol=force_tolerance_n,
            rel_tol=1.0e-12,
        ):
            raise ValueError("Physical state WOB contradicts axial stiffness/compression")
        if state.torque_drag_applied and state.weight_on_bit_n > expected_wob_n + force_tolerance_n:
            raise ValueError("Torque-and-drag WOB cannot exceed axial set-down availability")
        if (
            state.axial_stiffness_n_per_m == 0.0
            and state.axial_compression_m > tolerance_m
        ):
            raise ValueError("Physical state has compression without axial stiffness")
        if not state.torque_drag_applied and not math.isclose(
            state.hookload_n + state.weight_on_bit_n,
            state.suspended_buoyed_weight_n,
            abs_tol=force_tolerance_n,
            rel_tol=1.0e-12,
        ):
            raise ValueError("Physical state on_bottom axial force balance is contradictory")
        return
    if (
        state.bit_bottom_clearance_m <= 0.0
        or not math.isclose(
            state.string_feed_position_m,
            state.bit_depth_m,
            abs_tol=tolerance_m,
        )
        or abs(state.weight_on_bit_n) > force_tolerance_n
        or abs(state.axial_compression_m) > tolerance_m
    ):
        raise ValueError("Physical state off-bottom contact facts are contradictory")
    if not state.torque_drag_applied and not math.isclose(
        state.hookload_n,
        state.suspended_buoyed_weight_n,
        abs_tol=force_tolerance_n,
        rel_tol=1.0e-12,
    ):
        raise ValueError("Physical state off-bottom axial force balance is contradictory")


def advance_hoisting(
    current_state: PhysicalState,
    control_intent: ControlIntent,
    assembly: DrillStringAssembly,
    fluid_config: FluidConfig,
    axial_config: AxialMechanicsConfig,
    *,
    dt_ms: int,
    enforce_payload_limit: bool = True,
) -> HoistingUpdate:
    """Advance bounded surface feed, then solve the Phase 5 axial equilibrium.

    Sign convention: depth and effective block/string-feed position are
    positive down from the surface datum. While off bottom, feed position and
    bit position are equal. At bottom, the bit is constrained at hole depth;
    further permitted feed becomes axial compression. Vertical force balance
    is ``hookload + WOB = buoyed suspended string weight``.
    """

    if isinstance(dt_ms, bool) or not isinstance(dt_ms, int) or dt_ms <= 0:
        raise ValueError("dt_ms must be a positive integer")
    validate_axial_state(current_state, axial_config)

    target_position_m, requested_limit = _requested_surface_position(
        current_state,
        control_intent,
        axial_config,
    )
    contact_properties = suspended_string_properties(
        assembly,
        suspended_length_m=current_state.hole_depth_m,
        fluid_config=fluid_config,
        axial_config=axial_config,
    )
    maximum_contact_position_m = _maximum_contact_position(
        current_state.hole_depth_m,
        contact_properties,
    )
    if target_position_m > maximum_contact_position_m:
        target_position_m = maximum_contact_position_m
        requested_limit = True

    next_string_feed_position_m, next_string_feed_velocity_m_per_s = advance_feed_motion(
        current_position_m=current_state.string_feed_position_m,
        current_velocity_m_per_s=current_state.string_feed_velocity_m_per_s,
        target_position_m=target_position_m,
        axial_config=axial_config,
        control_intent=control_intent,
        dt_ms=dt_ms,
    )
    next_string_feed_position_m = min(
        max(next_string_feed_position_m, 0.0),
        axial_config.max_surface_string_position_m,
    )
    return equilibrate_hoisting_at_position(
        hole_depth_m=current_state.hole_depth_m,
        string_feed_position_m=next_string_feed_position_m,
        string_feed_velocity_m_per_s=next_string_feed_velocity_m_per_s,
        assembly=assembly,
        fluid_config=fluid_config,
        axial_config=axial_config,
        requested_limit=requested_limit,
        enforce_payload_limit=enforce_payload_limit,
    )


def equilibrate_hoisting_at_position(
    *,
    hole_depth_m: float,
    string_feed_position_m: float,
    string_feed_velocity_m_per_s: float,
    assembly: DrillStringAssembly,
    fluid_config: FluidConfig,
    axial_config: AxialMechanicsConfig,
    requested_limit: bool = False,
    enforce_payload_limit: bool = True,
) -> HoistingUpdate:
    """Solve vertical equilibrium at a supplied effective-feed coordinate.

    Phase 7 uses this narrow helper after causal hole growth: bit and feed
    advance together while retaining the already-commanded elastic set-down.
    It keeps depth ownership in drilling and axial equilibrium ownership here;
    no scheduler or bit-rock module reconstructs hookload/WOB independently.
    """

    for name, value in (
        ("hole_depth_m", hole_depth_m),
        ("string_feed_position_m", string_feed_position_m),
        ("string_feed_velocity_m_per_s", string_feed_velocity_m_per_s),
    ):
        if not is_finite_real(value) or (name != "string_feed_velocity_m_per_s" and value < 0.0):
            qualifier = "finite" if name == "string_feed_velocity_m_per_s" else "finite and non-negative"
            raise ValueError(f"{name} must be {qualifier}")
    if string_feed_position_m > axial_config.max_surface_string_position_m + _NUMERICAL_POSITION_TOLERANCE_M:
        raise ValueError("Effective surface feed exceeds its configured position limit")

    contact_properties = suspended_string_properties(
        assembly,
        suspended_length_m=hole_depth_m,
        fluid_config=fluid_config,
        axial_config=axial_config,
    )
    maximum_contact_position_m = _maximum_contact_position(
        hole_depth_m,
        contact_properties,
    )
    if string_feed_position_m > maximum_contact_position_m + _NUMERICAL_LENGTH_TOLERANCE_M:
        raise ValueError("Effective surface feed exceeds the modeled BHA neutral-point limit")

    # Contact is geometric. Do not use a tolerance here: treating a still
    # off-bottom feed position as contact would teleport bit depth and could
    # falsely prevent an off-bottom hydraulic baseline capture.
    on_bottom = string_feed_position_m >= hole_depth_m
    if not on_bottom:
        bit_depth_m = string_feed_position_m
        properties = suspended_string_properties(
            assembly,
            suspended_length_m=bit_depth_m,
            fluid_config=fluid_config,
            axial_config=axial_config,
        )
        axial_compression_m = 0.0
        weight_on_bit_n = 0.0
        hookload_n = properties.buoyed_weight_n
        clearance_m = hole_depth_m - bit_depth_m
        limit_active = requested_limit
    else:
        bit_depth_m = hole_depth_m
        properties = contact_properties
        raw_set_down_m = max(string_feed_position_m - bit_depth_m, 0.0)
        maximum_set_down_m = max(maximum_contact_position_m - bit_depth_m, 0.0)
        if raw_set_down_m > maximum_set_down_m + _NUMERICAL_LENGTH_TOLERANCE_M:
            raise RuntimeError("Hoisting feed exceeds the modeled BHA neutral-point limit")
        # Target feed is saturated at the neutral-point limit before movement.
        # Consequently compression, WOB, and feed remain one physical state:
        # no unrepresented excess displacement is stored after WOB caps.
        axial_compression_m = raw_set_down_m
        raw_weight_on_bit_n = properties.axial_stiffness_n_per_m * axial_compression_m
        # The target was already limited at the BHA neutral point. Recomputing
        # stiffness/weight here can differ by a few floating-point ulps from
        # the pre-move value used to form that target, so clamp only that
        # numerical boundary residue rather than admitting negative hookload.
        neutral_point_force_tolerance_n = max(
            _NUMERICAL_FORCE_TOLERANCE_N,
            2.0e-11
            * max(raw_weight_on_bit_n, properties.bha_buoyed_weight_n),
        )
        if raw_weight_on_bit_n > (
            properties.bha_buoyed_weight_n + neutral_point_force_tolerance_n
        ):
            raise RuntimeError("Hoisting WOB exceeds the modeled BHA neutral-point limit")
        weight_on_bit_n = min(raw_weight_on_bit_n, properties.bha_buoyed_weight_n)
        hookload_n = properties.buoyed_weight_n - weight_on_bit_n
        clearance_m = 0.0
        limit_active = requested_limit

    if enforce_payload_limit and hookload_n > axial_config.max_hookload_n:
        raise ValueError(
            "Modeled string payload exceeds AxialMechanicsConfig.max_hookload_n"
        )

    if (
        hookload_n < -_NUMERICAL_FORCE_TOLERANCE_N
        or weight_on_bit_n < -_NUMERICAL_FORCE_TOLERANCE_N
    ):
        raise RuntimeError("Vertical axial equilibrium produced a negative load")

    return HoistingUpdate(
        string_feed_position_m=string_feed_position_m,
        string_feed_velocity_m_per_s=string_feed_velocity_m_per_s,
        bit_depth_m=bit_depth_m,
        bit_bottom_clearance_m=max(clearance_m, 0.0),
        on_bottom=on_bottom,
        suspended_buoyed_weight_n=properties.buoyed_weight_n,
        available_bha_buoyed_weight_n=properties.bha_buoyed_weight_n,
        axial_stiffness_n_per_m=properties.axial_stiffness_n_per_m,
        axial_compression_m=axial_compression_m,
        hookload_n=max(hookload_n, 0.0),
        weight_on_bit_n=max(weight_on_bit_n, 0.0),
        hoist_limit_active=limit_active,
    )


def _requested_surface_position(
    state: PhysicalState,
    intent: ControlIntent,
    config: AxialMechanicsConfig,
) -> tuple[float, bool]:
    """Resolve the command-oriented effective surface feed target."""

    if intent.hoist_mode == "hold":
        requested_m = state.string_feed_position_m
    elif intent.hoist_mode == "move_to_depth":
        if intent.hoist_target_depth_m is None:
            raise ValueError("move_to_depth requires hoist_target_depth_m")
        requested_m = intent.hoist_target_depth_m
    elif intent.hoist_mode == "maintain_on_bottom":
        requested_set_down_m = (
            intent.set_down_distance_command_m if intent.set_down_enabled else 0.0
        )
        if not is_finite_real(requested_set_down_m) or requested_set_down_m < 0.0:
            raise ValueError("set_down_distance_command_m must be finite and non-negative")
        requested_m = state.hole_depth_m + requested_set_down_m
    else:
        raise ValueError(f"Unsupported hoist_mode: {intent.hoist_mode}")

    if not is_finite_real(requested_m):
        raise ValueError("Effective surface string target must be finite")
    bounded_m = min(max(requested_m, 0.0), config.max_surface_string_position_m)
    return bounded_m, not math.isclose(
        requested_m,
        bounded_m,
        abs_tol=_NUMERICAL_POSITION_TOLERANCE_M,
    )


def _maximum_contact_position(
    hole_depth_m: float,
    properties: SuspendedStringProperties,
) -> float:
    """Limit feed so the drill pipe is not placed into compression.

    The maximum is the zero-tension neutral point at the top of the represented
    BHA. No arbitrary design fraction is assumed; buckling inside the BHA is
    outside Phase 5.
    """

    if properties.axial_stiffness_n_per_m == 0.0:
        return hole_depth_m
    return hole_depth_m + (
        properties.bha_buoyed_weight_n / properties.axial_stiffness_n_per_m
    )


def advance_feed_motion(
    *,
    current_position_m: float,
    current_velocity_m_per_s: float,
    target_position_m: float,
    axial_config: AxialMechanicsConfig,
    control_intent: ControlIntent,
    dt_ms: int,
) -> tuple[float, float]:
    """Advance feed under the explicit reduced-order rig machinery envelope.

    The law is intentionally compact: it bounds velocity and acceleration
    without claiming drum, wire-rope, or sheave dynamics. A hold decelerates
    to rest rather than making feed velocity jump at a procedure boundary.
    """

    dt_s = dt_ms / 1_000.0
    if (
        control_intent.maximum_string_feed_speed_m_per_s is None
        and control_intent.maximum_string_feed_acceleration_m_per_s2 is None
        and control_intent.maximum_string_feed_braking_m_per_s2 is None
    ):
        # Direct axial-component callers intentionally retain their reduced
        # quasi-static velocity boundary. Its only parameter is a physical
        # m/s limit and its displacement is explicitly speed × seconds; it
        # has no hidden per-step coefficient or acceleration-state claim.
        maximum_step_m = axial_config.max_hoist_speed_m_per_s * dt_s
        difference_m = target_position_m - current_position_m
        if abs(difference_m) <= maximum_step_m:
            return target_position_m, 0.0
        next_position_m = current_position_m + math.copysign(maximum_step_m, difference_m)
        return next_position_m, (next_position_m - current_position_m) / dt_s
    configured_speed = control_intent.maximum_string_feed_speed_m_per_s
    max_speed = min(
        axial_config.max_hoist_speed_m_per_s,
        axial_config.max_hoist_speed_m_per_s if configured_speed is None else configured_speed,
    )
    acceleration = (
        control_intent.maximum_string_feed_acceleration_m_per_s2
        if control_intent.maximum_string_feed_acceleration_m_per_s2 is not None
        else axial_config.max_hoist_acceleration_m_per_s2
    )
    braking = (
        control_intent.maximum_string_feed_braking_m_per_s2
        if control_intent.maximum_string_feed_braking_m_per_s2 is not None
        else acceleration
    )
    # Resolve target approach and braking on deterministic internal partitions
    # so a one-second caller cannot accelerate through a nearby hold point.
    # This is only an actuator integration guard; the public physics cadence
    # and configured speed/acceleration envelopes remain unchanged.
    partition_count = max(1, math.ceil(dt_s / 0.01))
    partition_s = dt_s / partition_count
    position = current_position_m
    velocity = current_velocity_m_per_s
    for _ in range(partition_count):
        difference_m = target_position_m - position
        direction = (
            0.0
            if abs(difference_m) <= 1.0e-12
            else math.copysign(1.0, difference_m)
        )
        if (
            direction != 0.0
            and abs(difference_m) <= 1.0e-7
            and abs(velocity) <= braking * partition_s + 1.0e-12
        ):
            position = target_position_m
            velocity = 0.0
            continue
        if direction == 0.0:
            desired_velocity = 0.0
            rate = braking
        else:
            directed_velocity = velocity * direction
            if directed_velocity < 0.0:
                desired_velocity = direction * max_speed
                rate = braking
            else:
                # Pick an end velocity whose trapezoidal displacement during
                # this partition plus its remaining braking distance fits in
                # the distance to target.  This prevents finite-dt switching
                # from oscillating through an exact block-travel boundary.
                distance_m = abs(difference_m)
                discriminant = (
                    (braking * partition_s) ** 2
                    - 4.0
                    * braking
                    * (partition_s * directed_velocity - 2.0 * distance_m)
                )
                safe_end_speed = max(
                    0.0,
                    (
                        -braking * partition_s
                        + math.sqrt(max(discriminant, 0.0))
                    )
                    / 2.0,
                )
                desired_speed = min(max_speed, safe_end_speed)
                desired_velocity = direction * desired_speed
                rate = (
                    acceleration
                    if desired_speed >= directed_velocity
                    else braking
                )
        max_change = rate * partition_s
        velocity_delta = desired_velocity - velocity
        next_velocity = (
            desired_velocity
            if abs(velocity_delta) <= max_change
            else velocity + math.copysign(max_change, velocity_delta)
        )
        next_position = position + (velocity + next_velocity) * 0.5 * partition_s
        crossed = (
            direction != 0.0
            and (next_position - target_position_m) * direction >= 0.0
        )
        if crossed and abs(next_velocity) <= max_change + 1.0e-12:
            position = target_position_m
            velocity = 0.0
        else:
            position = next_position
            velocity = next_velocity
    return position, velocity
