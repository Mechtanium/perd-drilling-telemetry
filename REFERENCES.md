# Engineering references and provenance

This document records the public engineering sources and evidence classes used
by the current simulator. Source material informs reduced-order models; it does
not turn the simulator into a field-design tool or make an assumed parameter a
measured fact. Executable scenario values and per-well classifications live in
the packaged JSON calibration ledgers.

No local document path or nonredistributable manual is required to build, run,
or review the public source. Links below point to public landing pages, DOI
records, standards organizations, or manufacturer publications. A citation is
not an endorsement by its author or publisher.

## Provenance classes

The code and calibration ledgers use these classes:

| Class | Meaning |
| --- | --- |
| `STD` | Value or convention directly specified by a named public standard. |
| `OEM` | Public manufacturer specification used within its stated boundary. |
| `LIT` | Value or relation taken from a cited public paper, book landing page, report, or dataset. |
| `DERIVED` | Deterministic calculation from declared source values or model ownership. |
| `CALIBRATED` | Parameter/control directly conditioned or fitted to a named reference interval. |
| `CALIBRATED_PROXY` | Effective fitted parameter that closes a reduced-order response but is not a literal measured property. |
| `ASSUMED` | Explicit simulator assumption without a measurement claim. |
| `LEGACY` | Compatibility classification accepted by the low-level calibration type; it is not an independent current physical authority. |

`CALIBRATED_PROXY` is deliberately distinct from `CALIBRATED`. For example, an
effective energy value stored in a field named `ucs_pa` can be a calibrated
proxy for the Teale-style response without being a laboratory UCS measurement.

## Public model references

### Drilling operations and terminology

- International Association of Drilling Contractors, *IADC Drilling Manual*,
  13th ed., ISBN 978-0-9996235-6-5,
  [publisher landing page](https://store.iadc.org/product/iadc-drilling-manual-13th-ed).

This is a vocabulary and engineering-context reference. The project does not
redistribute it and does not claim that its generic procedure profile is a
verbatim IADC procedure.

### Minimum curvature

- Sawaryn, S. J. and Thorogood, J. L. (2005), “A Compendium of Directional
  Calculations Based on the Minimum Curvature Method,” *SPE Drilling &
  Completion* 20(1), 24–36,
  [doi:10.2118/84246-PA](https://doi.org/10.2118/84246-PA).

The implementation uses minimum-curvature spatial reconstruction, a stable
near-parallel ratio-factor series, and explicit rejection of an exact
180-degree reversal. Public coordinates are local to the scenario reference.

### Soft-string torque and drag

- Mirhaj, S. A., Kaarstad, E., and Aadnoy, B. S. (2016), “Torque and Drag
  Modeling; Soft-string versus Stiff-string Models,” SPE/IADC Middle East
  Drilling Technology Conference,
  [doi:10.2118/178197-MS](https://doi.org/10.2118/178197-MS).
- Aadnoy, B. S. and Andersen, K. (2001), “Design of Oil Wells Using Analytical
  Friction Models,” *Journal of Petroleum Science and Engineering* 32,
  [publisher record](https://www.sciencedirect.com/science/article/abs/pii/S0920410501001474).

The project implements a reduced-order soft-string/quasi-static integration.
It does not claim stiff-string bending, buckling, clearance/contact resolution,
or finite-element mechanics.

### Mechanical specific energy and bit-rock response

- Teale, R. (1965), “The Concept of Specific Energy in Rock Drilling,”
  *International Journal of Rock Mechanics and Mining Sciences & Geomechanics
  Abstracts* 2(1), 57–73,
  [doi:10.1016/0148-9062(65)90022-7](https://doi.org/10.1016/0148-9062(65)90022-7).

The simulator uses a transparent reduced-order energy balance. Generic cutting
efficiency, torque-radius factor, and formation multipliers are assumptions or
calibrated proxies as identified by their profiles. They are not universal PDC
bit coefficients.

### Rotary equipment reference

- NOV, *Top Drive Technologies* and TDS-10SH specifications,
  [public product page](https://www.nov.com/products/top-drive-systems) and
  [public brochure](https://www.nov.com/-/media/nov/files/products/rig/rig-equipment/top-drive-systems/top-drive-technologies-brochure.pdf).

The default `sourced_nov_tds_10sh_rotary_drive` uses the public output-side
continuous values of 182 rpm and 30,218 N m. Its continuous power envelope is
derived from the published 85 rpm at maximum continuous torque. The configured
lumped rotary inertia is `ASSUMED`; make-up, breakout, and static-brake ratings
are not used as continuous drilling torque.

### PDM equipment reference

- Baker Hughes, *Navi-Drill Motor Handbook*, 15th ed. (2020),
  [public handbook](https://www.bakerhughes.com/sites/bakerhughes/files/2020-11/Baker-Hughes-Navi-Drill-motor-handbook-15th-edition-2020.PDF).
- Baker Hughes, *5⅛-in. DuraMax D075-5095C Motor*,
  [public specification](https://dam.bakerhughes.com/m/6e65d205ca34a284/original/5-in-DuraMax-D075-5095C-Motor.pdf).

The named generic PDM preset uses public output-side flow/speed/pressure/torque
context. The simulator's finite power envelope and use of maximum operating
differential as a validity/stall boundary are transparent reduced-order choices,
not a reproduced OEM dynamometer curve. FORGE effective motor profiles have
their own ledger provenance and must not be mistaken for this named OEM preset.

### WITSML

- Energistics, *WITSML v1.4.1.1 Data Schema Overview*,
  [official overview](https://energistics.org/sites/default/files/witsml_data_schema_overview.html).
- Energistics, WITSML developer/user resources,
  [official standards page](https://energistics.org/witsml-developers-users).

The adapter emits a static subset of WITSML 1.4.1.1 well, wellbore, tubular,
BHA-run, log, and trajectory objects. It is not an implementation of the full
WITSML API, an ETP stream, a WITSML 2.x service, or a vendor mnemonic mapping.

## Generic parameter ledger

The table summarizes important generic defaults. Exact executable values and
validation live in the named configuration classes.

| Parameter or convention | Current value/behavior | Class | Scope |
| --- | --- | --- | --- |
| Physics cadence | 1 s normal operation | `ASSUMED` | Qualified lifecycle integration step; public EDR cadence is an integer multiple. |
| Generic pump displacement | 0.012 m³/system stroke | `ASSUMED` | Aggregate reduced-order pump, not a per-pump field count. |
| Generic fluid density | 1200 kg/m³ | `ASSUMED` | Axial buoyancy and decomposed hydraulics. |
| Generic fluid apparent viscosity | 0.001 Pa·s | `ASSUMED` | Low-Reynolds transition only; not a full mud rheology. |
| Generic bit | 0.2159 m PDC proxy | `ASSUMED` | Model-validity ranges are not equipment ratings. |
| Generic axial steel | 7850 kg/m³, 197 GPa | `LIT`/`ASSUMED` | Representative steel mechanics values, not a tubular certificate. |
| Generic soft-string friction | axial 0.25 | `ASSUMED` | Scenario-adjustable reduced-order friction factor. |
| Generated joint distribution | bounded normal around `run.pipe_length_m` | `ASSUMED` | Synthetic physical inventory; bounds are 75–125% with stand-capacity clipping. |
| Surface random variation | deterministic named streams | `ASSUMED` | Synthetic machinery/sensor variability, not measured noise. |

## Load boundaries

Load values are named by their physical boundary:

- privileged string `hookload_n` is the selected vertical or T&D-resolved
  string contribution;
- public/load-cell `hookload_n` (`surface_hookload_n` in physical truth) adds
  configured rig-side suspended assembly below the modeled load-cell boundary;
- `AxialMechanicsConfig.max_hookload_n` limits resolved string payload;
- `RigProfile.maximum_hookload_n` limits gross load-cell hookload;
- slips capacity applies to the lower string path while slips carry it.

The rig-side contribution is neither WOB nor an empirical output offset. It is
kept out of string/WOB equilibrium.

## Public FORGE records

The project bundles only compact adapted targets plus machine-readable
calibration ledgers. Raw source files are not needed at runtime and are not part
of the public source distribution. Dataset attribution and licensing are in
[THIRD_PARTY_DATA.md](THIRD_PARTY_DATA.md).

| Reference ID | Public record | Use in simulator |
| --- | --- | --- |
| `forge_16a_build_hold` | [Utah FORGE Well 16A(78)-32 Drilling Data, DOI 10.15121/1776602](https://gdr.openei.org/submissions/1283) | High-angle plan/trajectory and effective directional/T&D/PDM operating closure. |
| `forge_16b_directional` | [Utah FORGE Well 16B(78)-32 Drilling Data, DOI 10.15121/1998591](https://gdr.openei.org/submissions/1516) | Directional design/survey anchor and assumed synthetic operating controls. |
| `forge_56_32_vertical` | [Utah FORGE Well 56-32 Drilling Data and Logs, DOI 10.15121/1777170](https://gdr.openei.org/submissions/1295) | Vertical ROP, WOB, hookload, and related in-sample closure. |
| `forge_58_32_vertical` | [Utah FORGE Logs and Data from Deep Well 58-32, DOI 10.15121/1452735](https://gdr.openei.org/submissions/1006) | Vertical decomposed-hydraulics and operating closure. |
| `forge_78b_32_motor_vertical` | [Utah FORGE Well 78B-32 Daily Drilling Reports and Logs, DOI 10.15121/1814488](https://gdr.openei.org/submissions/1330) | Motor-assisted flow, DIFP, motor torque, ROP, WOB, and hookload closure. |

## What is conditioned, fitted, and synthetic

Each packaged ledger records every active nondefault reference-conditioned
parameter with executable path/value, source, provenance class, active status,
and booleans for conditioned, fitted, assumed, and held-fixed roles. The loader
validates those paths and values against the executable scenario.

Typical categories include:

- public plan/bit/nozzle/fluid facts (`LIT` or `DERIVED`);
- operating pump/RPM/set-down controls selected from an anchor interval
  (`CALIBRATED`);
- effective friction, BHA, motor, energy, and load-cell terms that close an
  incomplete reduced-order representation (`CALIBRATED_PROXY`);
- unobserved operation, equipment detail, synthetic tally, and surrounding
  formation (`ASSUMED`).

The FORGE 78B effective value in `formation.intervals[0].ucs_pa` is explicitly a
rotary-energy proxy required by the current response seam. It is not literal or
measured UCS. Its effective-energy/torque-factor relationship is not uniquely
identifiable from the same short fitting strip.

## Calibration and evaluation language

The bundled reference cases were fitted/conditioned during development against
selected public intervals. Reports call comparison against that same interval
`in_sample_calibration_closure`. A conditioned channel is never advertised as
held-out prediction. No independent held-out validation is currently packaged.

Version 0.1 does not expose a supported general-purpose automatic workflow for
arbitrary user data. The low-level `reference_strip` functions can fit one
explicit scalar against a caller-supplied causal simulation callback. That is a
developer API: the caller owns data normalization, units, source rights,
parameter selection, bounds, identifiability, and application to a later full
surface-start scenario.

Calibration changes parameters only. It never prepositions the physical string
or reconstructs unobserved history.

## Citation discipline

- Do not ship or link to private/local copies of standards, manuals, datasets,
  or field files.
- Do not call an `ASSUMED` or `CALIBRATED_PROXY` value measured.
- Do not call in-sample closure validation without the qualifier.
- Do not infer OEM identity for effective FORGE equipment profiles.
- Do not imply that deterministic synthetic inventory or surrounding operations
  are historical records.
