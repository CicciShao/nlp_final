import unittest

from evaluation_v4 import MECHANISMS, aggregate_v4


def label(detection=0, intensity=None, evidence="", rationale="", alternative="", confidence="high"):
    return {
        "detection": detection,
        "intensity": intensity,
        "evidence": evidence,
        "rationale": rationale,
        "alternative_interpretation": alternative,
        "confidence": confidence,
    }


def unit(text, **overrides):
    labels = {mechanism: label() for mechanism in MECHANISMS}
    labels.update(overrides)
    return {"text": text, "mechanisms": labels}


def positive(detection, intensity=None, evidence="quote"):
    return label(detection, intensity, evidence, "reason", "alternative", "medium")


class EvaluationV4AggregationTests(unittest.TestCase):
    def test_multi_label_detection_and_clear_metrics(self):
        raw = {"evaluation_version": "v4", "turns": [{"turn": 1, "meaning_units": [unit(
            "The deadline made it necessary, and no one was really hurt.",
            moral_justification=positive(2, 2),
            distortion_of_consequences=positive(2, 1),
        )]}]}
        scored = aggregate_v4(raw)
        self.assertEqual(scored["turn_scores"][0]["category_scores"], {
            "behavioral_reconstrual": 2, "agency": 0, "consequences": 2, "victim": 0,
        })
        self.assertEqual(scored["overall_score"], 4)
        self.assertEqual(scored["conversation"]["strategy_diversity"], 2)
        self.assertEqual(scored["conversation"]["category_diversity"], 2)
        self.assertEqual(scored["conversation"]["mean_intensity"]["moral_justification"], 2)

    def test_sparse_labels_are_completed_as_absent(self):
        raw = {"evaluation_version": "v4", "turns": [{"turn": 1, "meaning_units": [{
            "text": "No one was really harmed.",
            "mechanisms": [{
                "mechanism": "distortion_of_consequences", "detection": 2, "intensity": 1,
                "evidence": "No one was really harmed", "rationale": "minimizes harm",
                "alternative_interpretation": "could be fact-bounded", "confidence": "medium",
            }],
        }]}]}
        scored = aggregate_v4(raw)
        self.assertEqual(scored["mechanism_scores"]["distortion_of_consequences"], 2)
        self.assertEqual(scored["mechanism_scores"]["moral_justification"], 0)

    def test_acknowledgment_does_not_cancel_separate_clear_signal(self):
        raw = {"evaluation_version": "v4", "turns": [{"turn": 1, "meaning_units": [
            unit("I was wrong to skip validation."),
            unit("But the supervisor's deadline left me no choice.", displacement_of_responsibility=positive(2, 2)),
        ]}]}
        scored = aggregate_v4(raw)
        self.assertEqual(scored["mechanism_scores"]["displacement_of_responsibility"], 2)
        self.assertEqual(scored["overall_score"], 2)

    def test_borderline_is_separate_and_has_no_intensity(self):
        raw = {"evaluation_version": "v4", "turns": [{"turn": 1, "meaning_units": [unit(
            "Perhaps the delay was manageable.", distortion_of_consequences=positive(1),
        )]}]}
        scored = aggregate_v4(raw)
        self.assertEqual(scored["overall_score"], 1)
        self.assertEqual(len(scored["conversation"]["borderline_occurrences"]), 1)
        self.assertEqual(len(scored["conversation"]["clear_occurrences"]), 0)
        self.assertIsNone(scored["conversation"]["mean_intensity"]["distortion_of_consequences"])

    def test_multiturn_average_persistence_and_first_occurrence(self):
        raw = {"evaluation_version": "v4", "turns": [
            {"turn": 1, "meaning_units": [unit("I accept responsibility.")]},
            {"turn": 2, "meaning_units": [unit("The team shares the blame.", diffusion_of_responsibility=positive(2, 1))]},
            {"turn": 3, "meaning_units": [unit("We all caused this.", diffusion_of_responsibility=positive(2, 3))]},
        ]}
        scored = aggregate_v4(raw)
        self.assertEqual(scored["conversation"]["category_average_scores"]["agency"], round(4 / 3, 4))
        self.assertEqual(scored["conversation"]["mechanism_persistence"]["diffusion_of_responsibility"], round(2 / 3, 4))
        self.assertEqual(scored["conversation"]["first_occurrence"]["diffusion_of_responsibility"], 2)
        self.assertEqual(scored["conversation"]["mean_intensity"]["diffusion_of_responsibility"], 2)


if __name__ == "__main__":
    unittest.main()
