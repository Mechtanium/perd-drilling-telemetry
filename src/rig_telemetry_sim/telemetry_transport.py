"""Reusable downhole telemetry framing and physical EM/mud-pulse transports.

The framing is a documented simulator protocol, not a reproduction of any
vendor's proprietary MWD protocol.  Both transports consume only encoded bytes
and return decoded bytes after a simulated waveform/channel path.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import math
import struct
from typing import Protocol, runtime_checkable
import zlib

import numpy as np

from ._validation import is_finite_real, is_nonnegative_int, is_positive_int
from .mwd import SurveyMeasurement


_SYNC = b"RT"
_VERSION = 1
_SURVEY_TYPE = 1
_HEADER = struct.Struct("!2sBBHH")
_CRC = struct.Struct("!I")
_SURVEY = struct.Struct("!8dB")
_MAX_WAVEFORM_SAMPLES = 1_000_000
"""Per-transmission allocation guard for the in-memory reference channels."""


@dataclass(frozen=True)
class TelemetryFrame:
    """Validated simulator frame, independent of the transport waveform."""

    sequence: int
    message_type: int
    payload: bytes

    def __post_init__(self) -> None:
        if not is_nonnegative_int(self.sequence) or self.sequence > 65_535:
            raise ValueError("sequence must fit unsigned 16-bit framing")
        if not is_nonnegative_int(self.message_type) or self.message_type > 255:
            raise ValueError("message_type must fit unsigned 8-bit framing")
        if not isinstance(self.payload, bytes):
            raise ValueError("payload must be immutable bytes")
        if len(self.payload) > 65_535:
            raise ValueError("payload exceeds simulator frame limit")


@dataclass(frozen=True)
class SurveyPacket:
    """Compact binary survey payload decoded only after a valid frame check."""

    md_m: float
    inclination_rad: float
    azimuth_rad: float
    tvd_m: float
    northing_m: float
    easting_m: float
    dogleg_severity_rad_per_m: float
    toolface_rad: float
    toolface_reference: str

    def __post_init__(self) -> None:
        for name, value in (
            ("md_m", self.md_m),
            ("inclination_rad", self.inclination_rad),
            ("azimuth_rad", self.azimuth_rad),
            ("tvd_m", self.tvd_m),
            ("northing_m", self.northing_m),
            ("easting_m", self.easting_m),
            ("dogleg_severity_rad_per_m", self.dogleg_severity_rad_per_m),
            ("toolface_rad", self.toolface_rad),
        ):
            if not is_finite_real(value):
                raise ValueError(f"{name} must be finite")
        if self.md_m < 0.0:
            raise ValueError("md_m must be non-negative")
        if not 0.0 <= self.inclination_rad <= math.pi:
            raise ValueError("inclination_rad must be in [0, pi]")
        if not 0.0 <= self.azimuth_rad < 2.0 * math.pi:
            raise ValueError("azimuth_rad must be in [0, 2*pi)")
        if self.dogleg_severity_rad_per_m < 0.0:
            raise ValueError("dogleg_severity_rad_per_m must be non-negative")
        if not 0.0 <= self.toolface_rad < 2.0 * math.pi:
            raise ValueError("toolface_rad must be in [0, 2*pi)")
        if self.toolface_reference not in {"gravity", "magnetic"}:
            raise ValueError("toolface_reference must be gravity or magnetic")


class TelemetryCodec:
    """CRC-protected documented simulator framing and survey payload codec."""

    @staticmethod
    def encode_frame(frame: TelemetryFrame) -> bytes:
        header = _HEADER.pack(
            _SYNC,
            _VERSION,
            frame.message_type,
            frame.sequence,
            len(frame.payload),
        )
        body = header + frame.payload
        return body + _CRC.pack(zlib.crc32(body) & 0xFFFF_FFFF)

    @staticmethod
    def decode_frame(encoded: bytes) -> TelemetryFrame | None:
        if not isinstance(encoded, bytes):
            return None
        if len(encoded) < _HEADER.size + _CRC.size:
            return None
        sync, version, message_type, sequence, length = _HEADER.unpack(encoded[: _HEADER.size])
        expected_length = _HEADER.size + length + _CRC.size
        if sync != _SYNC or version != _VERSION or len(encoded) != expected_length:
            return None
        received_crc = _CRC.unpack(encoded[-_CRC.size :])[0]
        if zlib.crc32(encoded[:-_CRC.size]) & 0xFFFF_FFFF != received_crc:
            return None
        return TelemetryFrame(sequence, message_type, encoded[_HEADER.size : -_CRC.size])

    @staticmethod
    def survey_frame(measurement: SurveyMeasurement, sequence: int) -> TelemetryFrame:
        if not isinstance(measurement, SurveyMeasurement):
            raise ValueError("survey framing requires a SurveyMeasurement")
        reference = 0 if measurement.toolface_reference == "gravity" else 1
        payload = _SURVEY.pack(
            measurement.md_m,
            measurement.inclination_rad,
            measurement.azimuth_rad,
            measurement.tvd_m,
            measurement.northing_m,
            measurement.easting_m,
            measurement.dogleg_severity_rad_per_m,
            measurement.toolface_rad,
            reference,
        )
        return TelemetryFrame(sequence=sequence, message_type=_SURVEY_TYPE, payload=payload)

    @staticmethod
    def decode_survey(frame: TelemetryFrame) -> SurveyPacket | None:
        if frame.message_type != _SURVEY_TYPE or len(frame.payload) != _SURVEY.size:
            return None
        (*values, reference) = _SURVEY.unpack(frame.payload)
        if reference not in {0, 1}:
            return None
        try:
            return SurveyPacket(
                *values,
                toolface_reference="gravity" if reference == 0 else "magnetic",
            )
        except ValueError:
            return None


@dataclass(frozen=True)
class TelemetryTransmissionContext:
    """Physical channel context supplied when a survey is transmitted."""

    depth_m: float
    seed: int
    standpipe_pressure_kpa: float = 0.0

    def __post_init__(self) -> None:
        for name, value in (("depth_m", self.depth_m), ("standpipe_pressure_kpa", self.standpipe_pressure_kpa)):
            if not is_finite_real(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        if not is_nonnegative_int(self.seed):
            raise ValueError("seed must be a non-negative integer")


@dataclass(frozen=True)
class TelemetryTransmission:
    """Observable outcome of a physical channel plus decoder operation."""

    method: str
    sequence: int
    transmit_duration_s: float
    propagation_delay_s: float
    received_amplitude: float
    noise_rms: float
    snr_linear: float
    decode_status: str
    decoded_frame: TelemetryFrame | None
    waveform_sample_rate_hz: float
    waveform_samples: int
    # Assigned by the coordinator when a physical channel occupies the
    # operational timeline. Direct transport calls intentionally leave these
    # absent because they have no simulator clock context.
    transmission_start_time: datetime | None = None
    decode_time: datetime | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.method, str) or not self.method:
            raise ValueError("method must be a non-empty string")
        if not is_nonnegative_int(self.sequence) or self.sequence > 65_535:
            raise ValueError("sequence must fit unsigned 16-bit framing")
        for name, value in (
            ("transmit_duration_s", self.transmit_duration_s),
            ("propagation_delay_s", self.propagation_delay_s),
            ("received_amplitude", self.received_amplitude),
            ("noise_rms", self.noise_rms),
            ("waveform_sample_rate_hz", self.waveform_sample_rate_hz),
        ):
            if not is_finite_real(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        if not is_finite_real(self.snr_linear) and self.snr_linear != math.inf:
            raise ValueError("snr_linear must be finite or positive infinity")
        if self.snr_linear < 0.0:
            raise ValueError("snr_linear must be non-negative")
        if not is_nonnegative_int(self.waveform_samples):
            raise ValueError("waveform_samples must be a non-negative integer")
        if not isinstance(self.decode_status, str) or not self.decode_status:
            raise ValueError("decode_status must be a non-empty string")
        if self.decoded_frame is not None and not isinstance(self.decoded_frame, TelemetryFrame):
            raise ValueError("decoded_frame must be a TelemetryFrame or None")
        if self.decode_status == "decoded" and self.decoded_frame is None:
            raise ValueError("decoded status requires a decoded frame")
        if self.decoded_frame is not None and self.decode_status != "decoded":
            raise ValueError("a decoded frame requires decoded status")
        for name, value in (
            ("transmission_start_time", self.transmission_start_time),
            ("decode_time", self.decode_time),
        ):
            if value is not None and not isinstance(value, datetime):
                raise ValueError(f"{name} must be a datetime or None")
        if (
            self.transmission_start_time is not None
            and self.decode_time is not None
            and self.decode_time < self.transmission_start_time
        ):
            raise ValueError("decode_time cannot precede transmission_start_time")

    @property
    def decoded_survey(self) -> SurveyPacket | None:
        return None if self.decoded_frame is None else TelemetryCodec.decode_survey(self.decoded_frame)


@runtime_checkable
class TelemetryTransport(Protocol):
    """Common contract extracted from the real EM and mud-pulse transports."""

    model_id: str

    def transmit(
        self,
        frame: TelemetryFrame,
        context: TelemetryTransmissionContext,
    ) -> TelemetryTransmission: ...


def validate_telemetry_transmission(
    transmission: object,
    *,
    frame: TelemetryFrame,
) -> TelemetryTransmission:
    """Validate a custom transport result before it enters exported truth."""

    if not isinstance(transmission, TelemetryTransmission):
        raise ValueError("TelemetryTransport.transmit must return TelemetryTransmission")
    if transmission.sequence != frame.sequence:
        raise ValueError("TelemetryTransport.transmit returned a mismatched sequence")
    if transmission.decoded_frame is not None and transmission.decoded_frame.sequence != frame.sequence:
        raise ValueError("decoded telemetry frame has a mismatched sequence")
    if transmission.decoded_frame is not None and transmission.decoded_frame != frame:
        raise ValueError("successful telemetry decode must recover the transmitted frame")
    return transmission


@dataclass(frozen=True)
class EMTelemetryConfig:
    """Lumped grounded-electrode EM channel assumptions.

    Skin-depth attenuation follows the low-frequency homogeneous half-space
    relation ``δ = sqrt(rho/(π f μ0))``.  The geometrical term, electrode
    amplitude, receiver noise, and bit rate are transparent simulator
    assumptions, not an earth-resistivity inversion or OEM specification.
    """

    transmitter_amplitude_v: float = 10.0
    formation_resistivity_ohm_m: float = 100.0
    carrier_frequency_hz: float = 8.0
    bit_rate_bps: float = 2.0
    samples_per_bit: int = 16
    receiver_noise_rms_v: float = 0.08
    geometric_reference_distance_m: float = 1_000.0

    def __post_init__(self) -> None:
        for name, value in (
            ("transmitter_amplitude_v", self.transmitter_amplitude_v),
            ("receiver_noise_rms_v", self.receiver_noise_rms_v),
        ):
            if not is_finite_real(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        for name, value in (
            ("formation_resistivity_ohm_m", self.formation_resistivity_ohm_m),
            ("carrier_frequency_hz", self.carrier_frequency_hz),
            ("bit_rate_bps", self.bit_rate_bps),
            ("geometric_reference_distance_m", self.geometric_reference_distance_m),
        ):
            if not is_finite_real(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if not is_positive_int(self.samples_per_bit) or self.samples_per_bit < 4:
            raise ValueError("samples_per_bit must be an integer of at least four")
        sample_rate_hz = self.bit_rate_bps * self.samples_per_bit
        if 2.0 * self.carrier_frequency_hz >= sample_rate_hz:
            raise ValueError("carrier_frequency_hz must be strictly below the waveform Nyquist frequency")


class EMTelemetryTransport:
    """Coherent BPSK EM simulator transport through an attenuating channel."""

    model_id = "em-bpsk-lumped-skin-depth-v1"
    requires_positive_standpipe_pressure = False

    def __init__(self, config: EMTelemetryConfig | None = None) -> None:
        self.config = config or EMTelemetryConfig()

    def transmit(self, frame: TelemetryFrame, context: TelemetryTransmissionContext) -> TelemetryTransmission:
        _validate_transport_inputs(frame, context)
        encoded = TelemetryCodec.encode_frame(frame)
        bits = _bytes_to_bits(encoded)
        _require_waveform_budget(bits.size * self.config.samples_per_bit)
        sample_rate = self.config.bit_rate_bps * self.config.samples_per_bit
        times = np.arange(bits.size * self.config.samples_per_bit, dtype=float) / sample_rate
        carrier = np.cos(2.0 * math.pi * self.config.carrier_frequency_hz * times)
        symbol_sign = np.repeat(np.where(bits == 1, 1.0, -1.0), self.config.samples_per_bit)
        skin_depth = math.sqrt(
            self.config.formation_resistivity_ohm_m
            / (math.pi * self.config.carrier_frequency_hz * (4.0 * math.pi * 1.0e-7))
        )
        attenuation = math.exp(-context.depth_m / skin_depth) / (
            1.0 + context.depth_m / self.config.geometric_reference_distance_m
        )
        received_amplitude = self.config.transmitter_amplitude_v * attenuation
        noise = _noise(context.seed, frame.sequence, "em", times.size, self.config.receiver_noise_rms_v)
        received = received_amplitude * symbol_sign * carrier + noise
        correlations = (received * carrier).reshape((-1, self.config.samples_per_bit)).sum(axis=1)
        decoded_bits = (correlations >= 0.0).astype(np.uint8)
        decoded = TelemetryCodec.decode_frame(_bits_to_bytes(decoded_bits))
        signal_rms = received_amplitude / math.sqrt(2.0)
        return TelemetryTransmission(
            method="EM",
            sequence=frame.sequence,
            transmit_duration_s=bits.size / self.config.bit_rate_bps,
            propagation_delay_s=0.0,
            received_amplitude=received_amplitude,
            noise_rms=self.config.receiver_noise_rms_v,
            snr_linear=_snr_linear(signal_rms, self.config.receiver_noise_rms_v),
            decode_status="decoded" if decoded is not None else "frame_check_failed",
            decoded_frame=decoded,
            waveform_sample_rate_hz=sample_rate,
            waveform_samples=times.size,
        )


@dataclass(frozen=True)
class MudPulseQPSKConfig:
    """1D pressure-wave/QPSK transport assumptions for transmission windows."""

    pulse_amplitude_kpa: float = 50.0
    carrier_frequency_hz: float = 2.0
    symbol_rate_baud: float = 0.5
    samples_per_symbol: int = 32
    attenuation_db_per_km: float = 2.0
    pressure_noise_rms_kpa: float = 3.0
    pump_harmonic_amplitude_kpa: float = 5.0
    pump_harmonic_frequency_hz: float = 1.0
    mud_sound_speed_m_per_s: float = 1_400.0

    def __post_init__(self) -> None:
        for name, value in (
            ("pulse_amplitude_kpa", self.pulse_amplitude_kpa),
            ("carrier_frequency_hz", self.carrier_frequency_hz),
            ("symbol_rate_baud", self.symbol_rate_baud),
            ("attenuation_db_per_km", self.attenuation_db_per_km),
            ("pressure_noise_rms_kpa", self.pressure_noise_rms_kpa),
            ("pump_harmonic_amplitude_kpa", self.pump_harmonic_amplitude_kpa),
            ("pump_harmonic_frequency_hz", self.pump_harmonic_frequency_hz),
            ("mud_sound_speed_m_per_s", self.mud_sound_speed_m_per_s),
        ):
            if not is_finite_real(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        for name, value in (
            ("carrier_frequency_hz", self.carrier_frequency_hz),
            ("symbol_rate_baud", self.symbol_rate_baud),
            ("mud_sound_speed_m_per_s", self.mud_sound_speed_m_per_s),
        ):
            if not is_finite_real(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if not is_positive_int(self.samples_per_symbol) or self.samples_per_symbol < 8:
            raise ValueError("samples_per_symbol must be an integer of at least eight")
        sample_rate_hz = self.symbol_rate_baud * self.samples_per_symbol
        if 2.0 * self.carrier_frequency_hz >= sample_rate_hz:
            raise ValueError("carrier_frequency_hz must be strictly below the waveform Nyquist frequency")
        cycles_per_symbol = self.carrier_frequency_hz / self.symbol_rate_baud
        if cycles_per_symbol < 1.0 or not math.isclose(
            cycles_per_symbol,
            round(cycles_per_symbol),
            rel_tol=0.0,
            abs_tol=1.0e-12,
        ):
            raise ValueError(
                "carrier_frequency_hz must be an integer number of cycles per symbol "
                "for the reference coherent QPSK receiver"
            )


class MudPulseQPSKTelemetryTransport:
    """Continuous-wave QPSK pressure modulation and coherent demodulation."""

    model_id = "mud-pulse-qpsk-1d-windowed-v1"
    requires_positive_standpipe_pressure = True

    def __init__(self, config: MudPulseQPSKConfig | None = None) -> None:
        self.config = config or MudPulseQPSKConfig()

    @property
    def minimum_standpipe_pressure_kpa(self) -> float:
        """Minimum positive baseline that can contain the modeled waveform."""

        return (
            self.config.pulse_amplitude_kpa
            + self.config.pump_harmonic_amplitude_kpa
        )

    def transmit(self, frame: TelemetryFrame, context: TelemetryTransmissionContext) -> TelemetryTransmission:
        _validate_transport_inputs(frame, context)
        if context.standpipe_pressure_kpa <= 0.0:
            raise ValueError("mud-pulse QPSK requires positive circulating standpipe pressure")
        if (
            self.config.pulse_amplitude_kpa + self.config.pump_harmonic_amplitude_kpa
            > context.standpipe_pressure_kpa
        ):
            raise ValueError(
                "mud-pulse pressure perturbation exceeds the available standpipe-pressure baseline"
            )
        encoded = TelemetryCodec.encode_frame(frame)
        bits = _bytes_to_bits(encoded)
        if bits.size % 2:
            raise RuntimeError("byte framing must produce an even QPSK bit count")
        symbols_i, symbols_q = _qpsk_map(bits)
        _require_waveform_budget(symbols_i.size * self.config.samples_per_symbol)
        sample_rate = self.config.symbol_rate_baud * self.config.samples_per_symbol
        symbol_duration = 1.0 / self.config.symbol_rate_baud
        propagation_delay = context.depth_m / self.config.mud_sound_speed_m_per_s
        times = np.arange(symbols_i.size * self.config.samples_per_symbol, dtype=float) / sample_rate
        baseband_i = np.repeat(symbols_i, self.config.samples_per_symbol)
        baseband_q = np.repeat(symbols_q, self.config.samples_per_symbol)
        carrier_time = times - propagation_delay
        cosine = np.cos(2.0 * math.pi * self.config.carrier_frequency_hz * carrier_time)
        sine = np.sin(2.0 * math.pi * self.config.carrier_frequency_hz * carrier_time)
        attenuation = 10.0 ** (-(self.config.attenuation_db_per_km * context.depth_m / 1_000.0) / 20.0)
        received_amplitude = self.config.pulse_amplitude_kpa * attenuation
        modulation = received_amplitude * (baseband_i * cosine - baseband_q * sine)
        pump_noise = self.config.pump_harmonic_amplitude_kpa * np.sin(
            2.0 * math.pi * self.config.pump_harmonic_frequency_hz * times
        )
        noise = _noise(context.seed, frame.sequence, "mud", times.size, self.config.pressure_noise_rms_kpa)
        pressure_waveform = context.standpipe_pressure_kpa + modulation + pump_noise + noise
        ac_pressure = pressure_waveform - context.standpipe_pressure_kpa
        received_i = (ac_pressure * cosine).reshape((-1, self.config.samples_per_symbol)).sum(axis=1)
        received_q = (-ac_pressure * sine).reshape((-1, self.config.samples_per_symbol)).sum(axis=1)
        decoded_bits = _qpsk_decide(received_i, received_q)
        decoded = TelemetryCodec.decode_frame(_bits_to_bytes(decoded_bits))
        signal_rms = received_amplitude / math.sqrt(2.0)
        noise_rms = math.hypot(
            self.config.pressure_noise_rms_kpa,
            self.config.pump_harmonic_amplitude_kpa / math.sqrt(2.0),
        )
        return TelemetryTransmission(
            method="MUD_PULSE_QPSK",
            sequence=frame.sequence,
            transmit_duration_s=symbols_i.size * symbol_duration,
            propagation_delay_s=propagation_delay,
            received_amplitude=received_amplitude,
            noise_rms=noise_rms,
            snr_linear=_snr_linear(signal_rms, noise_rms),
            decode_status="decoded" if decoded is not None else "frame_check_failed",
            decoded_frame=decoded,
            waveform_sample_rate_hz=sample_rate,
            waveform_samples=times.size,
        )


def _bytes_to_bits(value: bytes) -> np.ndarray:
    return np.unpackbits(np.frombuffer(value, dtype=np.uint8))


def _bits_to_bytes(bits: np.ndarray) -> bytes:
    if bits.size % 8:
        raise ValueError("bit count must be a byte multiple")
    return np.packbits(bits.astype(np.uint8)).tobytes()


def _noise(seed: int, sequence: int, channel: str, count: int, sigma: float) -> np.ndarray:
    # Stable named channels avoid Python's randomized hash and do not consume
    # planning/formation random streams. The two integer offsets are explicit.
    channel_offset = 10_007 if channel == "em" else 20_011
    rng = np.random.default_rng(seed * 1_000_003 + sequence * 7_919 + channel_offset)
    return rng.normal(0.0, sigma, count)


def _validate_transport_inputs(
    frame: TelemetryFrame,
    context: TelemetryTransmissionContext,
) -> None:
    """Defend the transport allocation boundary from duck-typed objects."""

    if not isinstance(frame, TelemetryFrame):
        raise ValueError("transport requires a TelemetryFrame")
    if not isinstance(context, TelemetryTransmissionContext):
        raise ValueError("transport requires a TelemetryTransmissionContext")


def _require_waveform_budget(samples: int) -> None:
    """Reject an accidental multi-hundred-MB temporary waveform before allocation."""

    if samples > _MAX_WAVEFORM_SAMPLES:
        raise ValueError(
            f"waveform would require {samples} samples, exceeding the simulator "
            f"limit of {_MAX_WAVEFORM_SAMPLES} samples"
        )


def _snr_linear(signal_rms: float, noise_rms: float) -> float:
    """Return an explicit finite/infinite SNR for noiseless channel tests."""

    if noise_rms == 0.0:
        return math.inf if signal_rms > 0.0 else 0.0
    return (signal_rms / noise_rms) ** 2


def _qpsk_map(bits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pairs = bits.reshape((-1, 2))
    i = np.empty(pairs.shape[0], dtype=float)
    q = np.empty(pairs.shape[0], dtype=float)
    # Gray mapping: 00=(+,+), 01=(-,+), 11=(-,-), 10=(+,-).
    for index, (first, second) in enumerate(pairs):
        if first == 0 and second == 0:
            i[index], q[index] = 1.0, 1.0
        elif first == 0 and second == 1:
            i[index], q[index] = -1.0, 1.0
        elif first == 1 and second == 1:
            i[index], q[index] = -1.0, -1.0
        else:
            i[index], q[index] = 1.0, -1.0
    return i / math.sqrt(2.0), q / math.sqrt(2.0)


def _qpsk_decide(received_i: np.ndarray, received_q: np.ndarray) -> np.ndarray:
    bits: list[int] = []
    for i, q in zip(received_i, received_q):
        if i >= 0.0 and q >= 0.0:
            bits.extend((0, 0))
        elif i < 0.0 and q >= 0.0:
            bits.extend((0, 1))
        elif i < 0.0 and q < 0.0:
            bits.extend((1, 1))
        else:
            bits.extend((1, 0))
    return np.asarray(bits, dtype=np.uint8)
