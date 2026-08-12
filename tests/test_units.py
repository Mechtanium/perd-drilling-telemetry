from __future__ import annotations

import math
import unittest

from rig_telemetry_sim.units import (
    FOOT_TO_M,
    LBF_TO_N,
    PSI_TO_KPA,
    cubic_metres_per_minute_to_cubic_metres_per_second,
    cubic_metres_per_minute_to_gallons_per_minute,
    degrees_per_100ft_to_radians_per_metre,
    feet_to_metres,
    foot_pounds_force_to_newton_metres,
    gallons_per_minute_to_cubic_metres_per_minute,
    kilofeet_pounds_force_to_newton_metres,
    kilopascals_to_psi,
    kilopounds_force_to_newtons,
    metres_per_hour_to_metres,
    metres_to_feet,
    psi_to_kilopascals,
    radians_per_second_to_rpm,
    rpm_to_radians_per_second,
)


class ExplicitUnitBoundaryTests(unittest.TestCase):
    def test_pressure_psi_kpa_identity(self) -> None:
        self.assertAlmostEqual(psi_to_kilopascals(1.0), 6.894757293168)
        self.assertAlmostEqual(kilopascals_to_psi(PSI_TO_KPA), 1.0)

    def test_length_force_and_torque_identities(self) -> None:
        self.assertEqual(feet_to_metres(1.0), FOOT_TO_M)
        self.assertAlmostEqual(metres_to_feet(FOOT_TO_M), 1.0)
        self.assertAlmostEqual(kilopounds_force_to_newtons(1.0), 1_000.0 * LBF_TO_N)
        self.assertAlmostEqual(
            kilofeet_pounds_force_to_newton_metres(1.0),
            1_000.0 * foot_pounds_force_to_newton_metres(1.0),
        )

    def test_flow_rotation_rop_and_dls_identities(self) -> None:
        self.assertAlmostEqual(
            cubic_metres_per_minute_to_gallons_per_minute(
                gallons_per_minute_to_cubic_metres_per_minute(1.0)
            ),
            1.0,
        )
        self.assertAlmostEqual(
            cubic_metres_per_minute_to_cubic_metres_per_second(1.0), 1.0 / 60.0
        )
        self.assertAlmostEqual(metres_per_hour_to_metres(36.0, 10.0), 0.1)
        self.assertAlmostEqual(
            radians_per_second_to_rpm(rpm_to_radians_per_second(70.0)), 70.0
        )
        self.assertAlmostEqual(
            degrees_per_100ft_to_radians_per_metre(1.0),
            math.pi / 180.0 / (100.0 * FOOT_TO_M),
        )
