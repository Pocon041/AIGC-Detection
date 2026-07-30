import numpy as np

from cyclo_pilot.stage_mapping import (
    ProbeSpec,
    candidate_readout,
    frozen_probe_specs,
    localized_probe,
    map_correlations,
    response_power,
    stable_frequency_family,
)


def test_frozen_probes_have_unit_global_rms():
    probes = [
        localized_probe((8, 16, 16), spec)
        for spec in frozen_probe_specs()
    ]
    assert len(probes) == 4
    for probe in probes:
        assert np.isclose(np.sqrt(np.mean(probe**2)), 1.0, atol=1e-5)
        assert np.count_nonzero(np.any(probe != 0, axis=(1, 2))) == 1


def test_candidate_readout_finds_horizontal_tone():
    size = 256
    y, x = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    tone = np.cos(2 * np.pi * (8 / 64.0) * x)
    power = response_power(tone[None].astype(np.float32))
    values = candidate_readout(power, (4, 8, 12))
    assert values["sep8_x"] > values["sep4_x"]
    assert values["sep8_x"] > values["sep12_x"]


def test_stable_family_intersects_epsilons():
    rows = []
    for epsilon in (0.001, 0.003, 0.01):
        for sample in range(4):
            rows.append(
                {
                    "epsilon": epsilon,
                    "value_sep4_x": 10.0,
                    "value_sep8_x": 5.0 if sample < 2 else 0.0,
                    "value_sep6_x": 1.0,
                    "value_sep10_x": 0.5,
                }
            )
    families, stable = stable_frequency_family(
        rows,
        (0.001, 0.003, 0.01),
        top_fraction=0.25,
        probability_threshold=0.6,
    )
    assert all(values == ["sep4_x"] for values in families.values())
    assert stable == ["sep4_x"]


def test_map_correlations_are_pairwise():
    base = np.arange(16, dtype=np.float64).reshape(4, 4)
    result = map_correlations({0.001: base, 0.003: 2 * base, 0.01: base})
    assert len(result) == 3
    assert min(result.values()) > 0.999
