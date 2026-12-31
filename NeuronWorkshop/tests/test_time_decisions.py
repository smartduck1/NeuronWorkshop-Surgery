from unittest import TestCase
from neuronkit.time_decisions import Dialogue, Cue, revisions, deferred
from neuronkit.time_curriculum import directions, sidebars, corrections
from neuronkit.time_language import cues, contrasts, decoys


class TestTimelines(TestCase):
    def test_groups(self):
        used = set()
        for split in ["fit", "tune"]:
            samples = [
                *directions(split),
                *sidebars(split),
                *corrections(split),
                *[v.cue for v in revisions(split) + deferred(split)],
            ]
            for group in [directions(split), corrections(split), [v.cue for v in revisions(split)]]:
                self.assertEqual(len(group) % 3, 0)
                self.assertEqual([v.level for v in group], [0, 1, 2] * (len(group) // 3))
            for dialogue in revisions(split):
                steps = dialogue.steps(tuple)
                self.assertEqual(steps[-1], (1 + len(dialogue.cue.preface), dialogue.cue.level))
                self.assertLess(steps[0][0], steps[1][0])
                self.assertNotEqual(steps[0][1], steps[1][1])
            for v in deferred(split):
                self.assertEqual(v.steps(tuple), ())
            phrases = {a for v in samples for a in v.both()}
            self.assertEqual(len(phrases), len(samples) * 2)
            self.assertFalse(used & phrases)
            used |= phrases
        for fun in (cues, contrasts, decoys):
            self.assertFalse({a for q in fun("transfer") for a in q.both()} & used)

    def test_annotation_safety(self):
        cue = Cue(0, "abc", " xy", " qr")
        for events in [(("abc", 1),), (("abc", 2), ("abc", 0)), (("b", 2), ("abc", 0)), ()]:
            with self.assertRaises(ValueError):
                Dialogue(cue, events).steps(tuple)
        with self.assertRaises(ValueError):
            Dialogue(cue, (("abc", 0),)).steps(lambda v: v[::-1])
        with self.assertRaises(ValueError):
            revisions("unknown")
