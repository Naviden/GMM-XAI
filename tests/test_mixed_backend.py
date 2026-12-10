from __future__ import annotations

import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from gmm_xai.mixed_backend import MixedMixtureBackend, MixedMixtureBackendError


class MixedMixtureBackendTest(unittest.TestCase):
    @staticmethod
    def _mixed_frame() -> pd.DataFrame:
        rng = np.random.default_rng(112)
        rows: list[pd.DataFrame] = []
        for class_id, centre, preferred in [
            ("fact", -1.5, "amber"),
            ("foil", 1.7, "indigo"),
        ]:
            count = 90
            colour = np.where(
                rng.random(count) < 0.82,
                preferred,
                np.where(preferred == "amber", "indigo", "amber"),
            )
            rows.append(
                pd.DataFrame(
                    {
                        "measure": rng.normal(centre, 0.35, count),
                        "colour": pd.Categorical(
                            colour,
                            categories=["indigo", "amber"],
                            ordered=True,
                        ),
                        "class_id": class_id,
                    }
                )
            )
        frame = pd.concat(rows, ignore_index=True)
        frame["colour"] = pd.Categorical(
            frame["colour"], categories=["indigo", "amber"], ordered=True
        )
        return frame

    def test_mixed_fit_preserves_domains_labels_and_feature_order(self) -> None:
        frame = self._mixed_frame()
        backend = MixedMixtureBackend(n_init=3, max_iter=150)
        result = backend.fit_sample(
            frame,
            # Deliberately pass role lists in a different order: output order
            # must still follow the source table.
            categorical_features=["colour"],
            numeric_features=["measure"],
            sample_size_per_class=80,
            max_components=3,
            random_state=17,
        )

        self.assertEqual(
            list(result.samples.columns),
            ["measure", "colour", "class_id", "component"],
        )
        self.assertEqual(
            result.samples.groupby("class_id", observed=True).size().to_dict(),
            {"fact": 80, "foil": 80},
        )
        self.assertTrue(
            set(result.samples["colour"].astype(object)) <= {"indigo", "amber"}
        )
        self.assertIsInstance(result.samples["colour"].dtype, pd.CategoricalDtype)
        self.assertEqual(
            result.samples["colour"].cat.categories.tolist(),
            ["indigo", "amber"],
        )
        self.assertTrue(result.samples["colour"].cat.ordered)
        self.assertEqual(result.schema.class_order, ("fact", "foil"))
        self.assertGreater(result.elapsed_seconds, 0.0)
        self.assertIn("seconds=", result.stdout)
        self.assertTrue(np.isfinite(result.model_selection["bic"]).all())

        grouped = result.categorical_probabilities.groupby(
            ["class_id", "component", "feature"], observed=True
        )["probability"].sum()
        np.testing.assert_allclose(grouped.to_numpy(), 1.0, atol=1e-12)

    def test_same_seed_is_reproducible(self) -> None:
        frame = self._mixed_frame()
        backend = MixedMixtureBackend(n_init=3, max_iter=120)
        arguments = dict(
            numeric_features=["measure"],
            categorical_features=["colour"],
            sample_size_per_class=60,
            max_components=2,
            random_state=73,
        )
        first = backend.fit_sample(frame, **arguments)
        second = backend.fit_sample(frame, **arguments)

        assert_frame_equal(first.samples, second.samples)
        assert_frame_equal(
            first.model_selection.drop(columns="fit_seconds"),
            second.model_selection.drop(columns="fit_seconds"),
        )
        assert_frame_equal(
            first.candidate_models.drop(columns="fit_seconds"),
            second.candidate_models.drop(columns="fit_seconds"),
        )
        assert_frame_equal(
            first.categorical_probabilities,
            second.categorical_probabilities,
        )

    def test_numeric_only_supports_full_covariance(self) -> None:
        rng = np.random.default_rng(9)
        covariance = np.array([[0.5, 0.3], [0.3, 0.4]])
        frame = pd.DataFrame(
            np.vstack(
                [
                    rng.multivariate_normal([-1.0, 0.0], covariance, size=70),
                    rng.multivariate_normal([1.0, 0.5], covariance, size=70),
                ]
            ),
            columns=["first", "second"],
        )
        frame["class_id"] = np.repeat([4, 8], 70)

        result = MixedMixtureBackend(
            covariance_type="full", n_init=2, max_iter=120
        ).fit_sample(
            frame,
            sample_size_per_class=30,
            fixed_components=1,
            random_state=9,
        )

        self.assertEqual(result.schema.categorical_features, ())
        self.assertTrue(result.categorical_probabilities.empty)
        self.assertEqual(set(result.samples["class_id"]), {4, 8})
        self.assertTrue(
            np.isfinite(result.samples[["first", "second"]].to_numpy()).all()
        )
        covariance_value = result.components.iloc[0]["numeric_covariance"]
        self.assertEqual(np.asarray(covariance_value).shape, (2, 2))

    def test_categorical_only_supports_non_string_original_labels(self) -> None:
        rng = np.random.default_rng(22)
        count = 100
        frame = pd.DataFrame(
            {
                "code": np.concatenate(
                    [
                        rng.choice([10, 20, 40], count, p=[0.75, 0.2, 0.05]),
                        rng.choice([10, 20, 40], count, p=[0.05, 0.2, 0.75]),
                    ]
                ),
                "shape": np.concatenate(
                    [
                        rng.choice(["round", "square"], count, p=[0.9, 0.1]),
                        rng.choice(["round", "square"], count, p=[0.1, 0.9]),
                    ]
                ),
                "class_id": np.repeat(["left", "right"], count),
            }
        )
        result = MixedMixtureBackend(n_init=3, max_iter=150).fit_sample(
            frame,
            numeric_features=[],
            categorical_features=["code", "shape"],
            sample_size_per_class=75,
            max_components=3,
            random_state=22,
        )

        self.assertEqual(result.schema.numeric_features, ())
        self.assertEqual(
            result.schema.category_levels["code"], tuple(pd.unique(frame["code"]))
        )
        self.assertTrue(set(result.samples["code"]) <= {10, 20, 40})
        self.assertTrue(set(result.samples["shape"]) <= {"round", "square"})
        for value in result.components["numeric_mean"]:
            self.assertEqual(value, ())
        for value in result.components["numeric_covariance"]:
            self.assertEqual(value, ())

    def test_bic_recovers_clear_two_component_structure(self) -> None:
        rng = np.random.default_rng(31)
        observations = 500
        latent = np.repeat([0, 1], observations // 2)
        frame = pd.DataFrame(
            {
                "value": rng.normal(
                    np.where(latent == 0, -4.0, 4.0), 0.22, observations
                ),
                "kind": np.where(latent == 0, "cold", "hot"),
                "class_id": "one-class",
            }
        )
        result = MixedMixtureBackend(n_init=4, max_iter=200).fit_sample(
            frame,
            numeric_features=["value"],
            categorical_features=["kind"],
            sample_size_per_class=40,
            max_components=3,
            random_state=31,
        )

        self.assertEqual(int(result.model_selection.iloc[0]["selected_components"]), 2)
        selected = result.candidate_models.loc[result.candidate_models["selected"]]
        self.assertEqual(selected["n_components"].tolist(), [2])

    def test_feature_type_mapping_treats_integer_codes_as_categorical(self) -> None:
        frame = pd.DataFrame(
            {
                "amount": np.linspace(-1.0, 1.0, 30),
                "region": np.resize([3, 7, 11], 30),
                "class_id": np.repeat([0, 1], 15),
            }
        )
        backend = MixedMixtureBackend()
        schema = backend.validate_input(
            frame,
            feature_types={"amount": "continuous", "region": "nominal"},
            sample_size_per_class=10,
            max_components=2,
        )
        self.assertEqual(schema.numeric_features, ("amount",))
        self.assertEqual(schema.categorical_features, ("region",))
        self.assertEqual(schema.category_levels["region"], (3, 7, 11))

    def test_validation_rejects_missing_categorical_values(self) -> None:
        frame = pd.DataFrame(
            {
                "category": ["a", "b", None, "a", "b", "a"] * 2,
                "class_id": np.repeat([0, 1], 6),
            }
        )
        with self.assertRaisesRegex(ValueError, "missing"):
            MixedMixtureBackend().validate_input(
                frame,
                numeric_features=[],
                categorical_features=["category"],
                sample_size_per_class=10,
                max_components=2,
            )

    def test_nonconverged_candidate_is_not_eligible_for_selection(self) -> None:
        frame = self._mixed_frame()
        with self.assertRaisesRegex(
            MixedMixtureBackendError, "No valid mixture fit"
        ):
            MixedMixtureBackend(n_init=1, max_iter=1).fit_sample(
                frame,
                numeric_features=["measure"],
                categorical_features=["colour"],
                sample_size_per_class=20,
                fixed_components=1,
                random_state=1,
            )


if __name__ == "__main__":
    unittest.main()
