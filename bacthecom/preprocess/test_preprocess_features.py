"""Tests for source-neutral preprocessing rules."""

import unittest

import pandas as pd

from preprocess_features import (
    consciousness_flag,
    episode_duration_targets,
    hepatopathy_features,
    slug,
)


class NeutralFeatureTests(unittest.TestCase):
    def test_slug_and_consciousness_are_source_neutral(self):
        self.assertEqual(slug("Sí / ÚCI"), "si_uci")
        values = pd.Series(["normal", "coma", "sin somnolencia", "Sí", None])
        self.assertEqual(consciousness_flag(values).tolist(), [0, 1, 0, 1, 0])

    def test_hepatopathy_features_preserve_row_alignment(self):
        frame = pd.DataFrame({"hepatopatia_ligera": ["si", None]}, index=[4, 9])
        result = hepatopathy_features(frame)
        self.assertEqual(result.index.tolist(), [4, 9])
        self.assertEqual(result.hepatopatia_yes_no.tolist(), [1.0, 0.0])

    def test_episode_duration_prefers_death_and_rejects_impossible_dates(self):
        frame = pd.DataFrame({
            "fecha_ingreso": ["2026-01-01", "2026-01-01", "2026-01-01"],
            "fecha_hemocultivo": ["2026-01-03", "2026-01-03", "2026-01-03"],
            "fecha_alta": ["2026-01-10", "2026-01-10", "2025-12-31"],
            "fecha_mortalidad": [None, "2026-01-07", None],
            "duracion_hospitalizacion": ["9", "6", "99"],
        })
        result = episode_duration_targets(frame)
        self.assertEqual(result.duracion_episodio_ingreso.tolist()[:2], [9.0, 6.0])
        self.assertEqual(result.duracion_episodio_hemocultivo.tolist()[:2], [7.0, 4.0])
        self.assertTrue(pd.isna(result.iloc[2]).all())


if __name__ == "__main__":
    unittest.main()
