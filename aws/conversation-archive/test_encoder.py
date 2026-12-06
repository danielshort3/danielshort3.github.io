"""Opt-in local parity check. Set ARCHIVE_ENCODER_MODEL_DIR to the two model assets."""

import http.client
import json
import os
import unittest
from pathlib import Path

import numpy as np

from encoder import Encoder, HIDDEN_SIZE


@unittest.skipUnless(os.environ.get("ARCHIVE_ENCODER_MODEL_DIR"), "Local model directory required")
class QueryEncoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = Path(os.environ["ARCHIVE_ENCODER_MODEL_DIR"])
        cls.encoder = Encoder(folder / "weights.npz", folder / "tokenizer.json")

    def test_matches_local_ollama(self):
        queries = [
            "folding a fictional trail map", "Which summer pears are ready to bake?",
            "frame_axis(angle=2) raises an index error", "pencilling a wetland on a paper chart",
            "水彩の色を混ぜる", "café naïve — terracotta", "👟🌿",
            " ".join(["a red lantern on a paper map of the blue river"] * 15),
        ]
        body = json.dumps({"model": "nomic-embed-text:latest", "input": ["search_query: " + q for q in queries]})
        connection = http.client.HTTPConnection("127.0.0.1", 11434, timeout=80)
        try:
            connection.request("POST", "/api/embed", body, {"Content-Type": "application/json"})
            response = connection.getresponse()
            self.assertEqual(response.status, 200)
            expected = np.asarray(json.load(response)["embeddings"], dtype=np.float32)
        finally:
            connection.close()
        expected /= np.linalg.norm(expected, axis=1, keepdims=True)
        actual = np.stack([self.encoder.encode(q) for q in queries])
        self.assertEqual(actual.shape, (len(queries), HIDDEN_SIZE))
        self.assertEqual(actual.dtype, np.float32)
        np.testing.assert_allclose(np.linalg.norm(actual, axis=1), 1, atol=2e-6)
        self.assertGreater(float(np.min(np.einsum("ij,ij->i", expected, actual))), 0.99995)

    def test_query_bounds(self):
        for value in (None, "", " \t", "x" * 1025):
            with self.subTest(value_type=type(value).__name__, length=len(value or "")):
                with self.assertRaises(ValueError):
                    self.encoder.encode(value)


if __name__ == "__main__":
    unittest.main()
