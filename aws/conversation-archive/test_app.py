"""Synthetic integration coverage, including the real FTS reader and quantized matrix ranking."""
import base64
import gzip
import hashlib
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import app
from prepare_snapshot import KINDS, MAP_TYPE, SCHEMA


def event(action, **args):
    return {
        "version": "2.0",
        "requestContext": {"http": {"method": "POST"}, "authorizer": {"iam": {"userArn": "synthetic-role"}}},
        "headers": {"content-type": "application/json"},
        "isBase64Encoded": False,
        "body": json.dumps({"action": action, **args}),
    }


def unpack(reply):
    data = reply["body"]
    if reply["isBase64Encoded"]:
        data = gzip.decompress(base64.b64decode(data))
    return json.loads(data)


def fixture(folder):
    dbpath = folder / "fixture.sqlite"
    db = sqlite3.connect(dbpath)
    db.executescript(SCHEMA)
    catalog, pieces = [], []
    for sid in range(1, 86):
        kind = ("ChatGPT", "Codex", "Group chat")[(sid - 1) % 3]
        key = f"fixture-{sid}"
        title = f"Common archival question {sid}"
        when = "2024-01-15" if sid % 2 else "2023-08-15"
        db.execute("INSERT INTO sources VALUES(?,?,?,?,?,?,?)", (sid, kind, key, title, when, "last", sid == 1))
        catalog.append(dict(sid=sid, key=key, kind=kind, name=title, date=when))
        db.execute("INSERT INTO nodes VALUES(?,?,?,?,?,?,?)", (sid, 0, "root", None, None, None, False))
        messages = [
            ("title", "title", title),
            ("first", "user", "Common words with Straße, literal _under.score and a quoted \"z\"."),
            ("last", "assistant", "Common final answer about crocuses. Winter soil improves bulbs."),
        ]
        if sid == 1:
            messages.append(("alternate", "assistant", "Separate original branch. " + "p" * 60_000))
        for n, (anchor, role, body) in enumerate(messages):
            uid = sid * 10 + n
            db.execute("INSERT INTO units VALUES(?,?,?,?,?,?,?)", (uid, sid, anchor, role, when, role, body))
            db.execute("INSERT INTO terms(rowid,body) VALUES(?,?)", (uid, body.casefold()))
            if n:
                parent = "root" if n == 1 else "first"
                stamp = "2024-01-15T01:02:03Z" if n == 2 else 1_700_000_000
                db.execute("INSERT INTO nodes VALUES(?,?,?,?,?,?,?)", (sid, n, anchor, parent, uid, stamp, n == 3))
            # All passages tie before the original title penalty. One vector is shared across chats.
            pieces.append((uid, sid, 0, 0, min(len(body), 1500), int(when.replace("-", "")),
                           KINDS[kind], role == "user", role == "title"))
    db.commit()
    db.close()
    (folder / "conversations.sqlite.gz").write_bytes(gzip.compress(dbpath.read_bytes()))
    (folder / "catalog.json.gz").write_bytes(gzip.compress(app.json_text(catalog).encode()))
    vectors = np.zeros((1, 768), dtype=np.int8)
    vectors[0, 0] = 127
    np.save(folder / "vectors.npy", vectors, allow_pickle=False)
    np.save(folder / "scales.npy", np.array([1 / 127], dtype=np.float32), allow_pickle=False)
    np.save(folder / "passages.npy", np.array(pieces, dtype=MAP_TYPE), allow_pickle=False)
    for name in ("weights.npz", "tokenizer.json"):
        (folder / name).write_bytes(b"synthetic model stub")
    digests = {name: app.sha256(folder / name) for name in app.OBJECTS}
    version = hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()[:24]
    manifest = dict(format=1, version=version, model="test-model", conversations=len(catalog), files=0,
                    units=len(pieces), passages=len(pieces), vectors=1, sanitizedUnits=0, objects=digests)
    (folder / "manifest.json").write_text(app.json_text(manifest), encoding="utf8")


class ArchiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.archive = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.archive.cleanup)
        fixture(Path(cls.archive.name))

    def setUp(self):
        self.cache = tempfile.TemporaryDirectory()
        self.addCleanup(self.cache.cleanup)
        self.downloaded = []

        def download(name, stream):
            self.downloaded.append(name)
            stream.write((Path(self.archive.name) / name).read_bytes())

        self.snapshot = app.Snapshot(download, self.cache.name)
        self.addCleanup(lambda: self.snapshot.__dict__.pop("matrices", None))
        active = patch.object(app, "active_snapshot", return_value=self.snapshot)
        self.active = active.start()
        self.addCleanup(active.stop)

    def send(self, action, **args):
        response = app.handler(event(action, **args), None)
        self.assertEqual(response["statusCode"], 200, response["body"][:200])
        self.assertIn("no-store", response["headers"]["Cache-Control"])
        return unpack(response)

    def test_auth_errors_and_limits_do_not_read_content(self):
        guest = event("status")
        guest["requestContext"].pop("authorizer")
        wrong_method = event("status")
        wrong_method["requestContext"]["http"]["method"] = "GET"
        wrong_type = event("status")
        wrong_type["headers"] = {}
        invalid_base64 = {**event("status"), "body": "$", "isBase64Encoded": True}
        for request, code in [
                (guest, 403), (wrong_method, 405), (wrong_type, 415), (invalid_base64, 400),
                (event("upload"), 400), (event("library", path="../../private"), 400),
                (event("search", q="a" * 1025), 400), (event("search", q="a", mine="false"), 400),
                (event("search", q="a", kind=["Codex"]), 400), (event("search", q="a", **{"from": "2024-02-30"}), 400),
                (event("search", q="a", **{"from": "2024-02-01", "to": "2023-03-01"}), 400),
                (event("conversation", sid=True), 400), (event("context", uid=1, lo=0, hi=8193), 400),
                ({**event("search"), "body": "x" * 17000}, 413)]:
            with self.subTest(code=code, action=request["body"][:24]):
                self.assertEqual(app.handler(request, None)["statusCode"], code)
        self.active.assert_not_called()
        self.assertEqual(self.downloaded, ["manifest.json"])

    def test_pinned_failover_rejects_mixed_releases_before_reading_data(self):
        for action, args in [("library", {}), ("search", {"q": "crocuses"}), ("conversation", {"sid": 1})]:
            result = app.handler(event(action, snapshot="0" * 24, **args), None)
            self.assertEqual(result["statusCode"], 409)
        self.assertEqual(self.downloaded, ["manifest.json"])
        self.assertEqual(self.send("status", snapshot=self.snapshot.identity), self.send("status"))

    def test_metadata_files_scope_and_lazy_assets(self):
        status = self.send("status")
        self.assertTrue(status["ready"] and status["lexical"])
        self.assertEqual(status["embedded"], 1)
        self.assertEqual(self.send("coverage"), {})
        for args in ({"scope": "files"}, {"kind": "File"}, {"ext": "json"}):
            result = self.send("results", q="unrelated", **args)
            self.assertEqual(result["hits"], [])
        self.assertEqual(self.downloaded, ["manifest.json"])
        library = self.send("library")
        self.assertEqual((library["identity"], len(library["chats"]), library["files"]), (status["identity"], 85, []))
        self.assertEqual(self.downloaded, ["manifest.json", "catalog.json.gz"])
        self.send("library")
        self.assertEqual(self.downloaded.count("catalog.json.gz"), 1)

    def test_warmup_prepares_once_and_retries_an_incomplete_attempt(self):
        guest = event("warmup")
        guest["requestContext"].pop("authorizer")
        self.assertEqual(app.handler(guest, None)["statusCode"], 403)
        self.assertEqual(app.handler(event("warmup", q="unused"), None)["statusCode"], 400)
        self.active.assert_not_called()
        with patch("encoder.Encoder", autospec=True) as factory:
            encode = factory.return_value.encode
            encode.side_effect = [RuntimeError("temporary"), np.ones(768, dtype=np.float32)]
            self.assertEqual(app.handler(event("warmup"), None)["statusCode"], 503)
            self.assertFalse(self.snapshot.search_prepared)
            self.assertEqual(self.send("warmup"), {"ready": True})
            self.assertEqual(self.send("warmup"), {"ready": True})
            self.assertEqual(encode.call_count, 2)
            self.assertEqual(len(self.snapshot.search_cache), 0)
        self.assertCountEqual(self.downloaded, ["manifest.json", "conversations.sqlite.gz", "vectors.npy",
                                                "scales.npy", "passages.npy", "weights.npz", "tokenizer.json"])

    def test_literal_offsets_unicode_filters_and_history_replay(self):
        page = self.send("search", q="“STRASSE”")
        self.assertEqual((page["mode"], page["total"], len(page["hits"])), ("exact", 85, 30))
        self.assertFalse(page["cached"])
        self.assertFalse(page["capped"])
        hits = list(page["hits"])
        for offset in (30, 60):
            next_page = self.send("search", q="“STRASSE”", offset=offset)
            self.assertTrue(next_page["cached"])
            hits.extend(next_page["hits"])
        self.assertEqual(len({hit["sid"] for hit in hits}), 85)
        self.assertTrue(all(hit["literal"] == "Straße" and hit["anchor"] == "first" for hit in hits))
        hit = hits[0]
        ctx = self.send("context", uid=hit["uid"], lo=hit["lo"], hi=hit["hi"])
        self.assertEqual((ctx["anchor"], ctx["matched"]), ("first", "Straße"))
        self.assertEqual(len(ctx["leading"] + ctx["matched"] + ctx["trailing"]), ctx["length"])
        dates = {"from": "2024-01-01", "to": "2024-02-01"}
        scoped = self.send("results", q="common", exact=True, kind="Codex", mine=True, **dates)
        self.assertTrue(scoped["hits"])
        self.assertTrue(all(h["role"] == "user" and h["sourceKind"] == "Codex"
                            and h["date"] == "2024-01-15" for h in scoped["hits"]))
        for query in ("_under.score", '"z"', "ß", "‘%", "s\0z"):
            with self.subTest(query=query):
                self.assertEqual(self.send("search", q=query, exact=True)["total"], 0 if query in ("‘%", "s\0z") else 85)

    def test_message_matches_searches_all_branch_messages_as_literal_substrings(self):
        self.assertEqual(self.send("messageMatches", q="archival question"), {"sids": []})
        self.assertEqual(self.send("messageMatches", q="separate ORIGINAL branch"), {"sids": [1]})
        self.assertEqual(self.send("messageMatches", q='"STRASSE"'), {"sids": []})
        self.assertEqual(self.send("messageMatches", q='"z"')["sids"], list(range(1, 86)))
        self.assertEqual(self.send("messageMatches", q="STRASSE")["sids"], list(range(1, 86)))
        for short in ("ß", "ss", "z"):
            self.assertEqual(self.send("messageMatches", q=short)["sids"], list(range(1, 86)))
        self.assertEqual(self.send("messageMatches", q="  common ")["sids"], [])
        self.assertEqual(self.send("messageMatches", q="s\0z")["sids"], [])
        for invalid in ("", "x" * 1025, [], None):
            self.assertEqual(app.handler(event("messageMatches", q=invalid), None)["statusCode"], 400)
        self.assertEqual(self.downloaded, ["manifest.json", "conversations.sqlite.gz"])

    def test_theme_stable_passages_dedup_and_exact_upgrade(self):
        class Encoder:
            def encode(self, text):
                vector = np.zeros(768, dtype=np.float32)
                vector[0] = 1
                return vector
        self.snapshot.encoder = Encoder()
        first = self.send("search", q="invented theme")
        rest = [self.send("search", q="invented theme", offset=offset) for offset in (30, 60)]
        self.assertEqual([len(p["hits"]) for p in [first, *rest]], [30, 30, 20])
        self.assertTrue(first["capped"] and all(p["cached"] for p in rest))
        hits = [hit for p in [first, *rest] for hit in p["hits"]]
        self.assertEqual([h["sid"] for h in hits], list(range(1, 81)))
        self.assertTrue(all(h["role"] == "user" and h["match"] == "theme" for h in hits))
        literal = self.send("search", q="STRASSE", mine=True)
        self.assertTrue(literal["hits"] and all(h["literal"] == "Straße" for h in literal["hits"]))
        self.assertFalse(any(h["sourceKind"] == "Group chat" for h in literal["hits"]))
        self.assertEqual(self.send("search", q="STRASSE", mine=True, kind="Group chat")["hits"], [])
        self.assertNotIn("weights.npz", self.downloaded)

    def test_gzip_branch_parents_pagination_and_unknown_ids(self):
        with patch.object(app, "NODE_PAGE", 2):
            first = self.send("conversation", sid=1)
            second_reply = app.handler(event("conversation", sid=1, cursor=first["next"]), None)
            second = unpack(second_reply)
        self.assertEqual((first["current"], first["archived"], first["next"], second["next"]), ("last", True, 2, None))
        self.assertTrue(second_reply["isBase64Encoded"])
        self.assertEqual(first["rows"][0], ["root", None, None, None, None, False])
        self.assertEqual(second["rows"][0][:4], ["last", "first", "assistant", "2024-01-15T01:02:03Z"])
        self.assertEqual(second["rows"][1][0:4], ["alternate", "first", "assistant", 1_700_000_000])
        self.assertTrue(second["rows"][1][5] and second["rows"][1][4].endswith("p" * 60_000))
        self.assertEqual(app.handler(event("conversation", sid=9000), None)["statusCode"], 404)
        self.assertEqual(app.handler(event("context", uid=9000, lo=0, hi=0), None)["statusCode"], 404)

    def test_interrupted_download_never_promotes_partial_objects(self):
        original = self.snapshot.download
        self.snapshot.download = lambda name, stream: stream.write(b"broken")
        with self.assertRaisesRegex(RuntimeError, "integrity"):
            self.snapshot.file("catalog.json.gz")
        self.assertFalse((self.snapshot.cache / "catalog.json.gz").exists())
        self.assertFalse(list(self.snapshot.cache.glob("*.part")))
        self.snapshot.download = original
        self.assertEqual(len(self.send("library")["chats"]), 85)
        renewed = app.Snapshot(original, self.cache.name)
        self.assertEqual(len(renewed.library["chats"]), 85)
        self.assertEqual(self.downloaded.count("catalog.json.gz"), 1)


if __name__ == "__main__":
    unittest.main()
