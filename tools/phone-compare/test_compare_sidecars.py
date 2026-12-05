"""Unit checks for sidecar_to_arpa() and en_gaps.tsv probe hygiene."""

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import compare as cmp  # noqa: E402


class TestSidecarRefs(unittest.TestCase):
    def test_diphthongs_merge_including_oy(self):
        segs = [
            ["b", None, 0.0, 0.1],
            ["ɔ\u0320", 1, 0.1, 0.2],
            ["ɪ\u0320", 1, 0.2, 0.3],
            ["p", None, 0.3, 0.4],
            ["e\u0320", 1, 0.4, 0.5],
            ["i\u0320", 1, 0.5, 0.6],
            ["a\u0320", 1, 0.6, 0.7],
            ["ʊ\u031f", 1, 0.7, 0.8],
        ]
        self.assertEqual(cmp.sidecar_to_arpa(segs), ["B", "OY", "P", "EY", "AW"])

    def test_cross_word_ao_ih_does_not_merge_into_oy(self):
        # "saw is": AO(stress=1) followed by IH(stress=0) must stay AO, IH.
        segs = [
            ["s", None, 0.0, 0.1],
            ["ɔ\u0320", 1, 0.1, 0.2],
            ["ɪ\u0320", 0, 0.2, 0.3],
            ["z", None, 0.3, 0.4],
        ]
        self.assertEqual(cmp.sidecar_to_arpa(segs), ["S", "AO", "IH", "Z"])

    def test_flap_and_glottal_stop(self):
        segs = [
            ["w", None, 0.0, 0.1],
            ["ɔ\u0320", 1, 0.1, 0.2],
            ["ɾ", None, 0.2, 0.22],
            ["ɚ\u031f", 0, 0.22, 0.3],
            ["ʔ", None, 0.3, 0.33],
            ["æ\u0320", 1, 0.33, 0.45],
        ]
        self.assertEqual(cmp.sidecar_to_arpa(segs), ["W", "AO", "DX", "ER", "AE"])

    def test_en_gaps_probe_disjoint_from_asr_sentences(self):
        asr_path = os.path.join(REPO, "tools", "asr", "sentences.tsv")
        asr_sents = set()
        with open(asr_path) as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 2:
                    asr_sents.add(parts[1].strip().lower())
        probe_path = os.path.join(HERE, "probes", "en_gaps.tsv")
        ids = set()
        with open(probe_path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                grp, sid, phone, text = line.split("\t", 3)
                self.assertNotIn(sid, ids, f"duplicate id {sid}")
                ids.add(sid)
                self.assertNotIn(text.strip().lower(), asr_sents, f"{sid} overlaps sentences.tsv")
                self.assertTrue(phone.isupper(), f"invalid ARPAbet target {phone}")
        self.assertGreaterEqual(len(ids), 40)


if __name__ == "__main__":
    unittest.main()
