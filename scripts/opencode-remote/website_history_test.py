"""Synthetic OpenCode history checks. Never opens the installed profile."""

from contextlib import closing, redirect_stderr, redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest


spec = importlib.util.spec_from_file_location("history", Path(__file__).with_name("website_history.py"))
history = importlib.util.module_from_spec(spec)
spec.loader.exec_module(history)
CHAT = "ses_" + "a" * 48
FORK = "ses_" + "a0" * 6 + "Z1" * 7
NESTED = "ses_" + "b" * 12 + "B" * 14
FOLDER = "aa123456-aaaa-4321-bbbb-123456abcdef"
TAG = {"version": 1, "administrator": "ab" * 12, "launchID": "0123456789_-abcdefghij"}


class HistoryTest(unittest.TestCase):
  def setUp(self):
    temporary = tempfile.TemporaryDirectory()
    self.addCleanup(temporary.cleanup)
    self.local = Path(temporary.name)
    self.directory = self.local / "OpenCode Remote/workspaces" / FOLDER / "Session files"
    self.database = self.local / "OpenCode/Profile/data/opencode/opencode.db"
    self.database.parent.mkdir(parents=True)
    with closing(sqlite3.connect(self.database)) as db:
      db.executescript("""
        CREATE TABLE session_v2 (id, parent_id, directory, metadata, fork_session_id, fork_boundary);
        CREATE TABLE session_message (session_id, id, seq, type, time_updated, data);
        CREATE TABLE session_part (session_id, message_id, ordinal, type, data);
      """)
      db.execute("INSERT INTO session_v2 VALUES (?, NULL, ?, ?, NULL, NULL)",
                 (CHAT, self.directory.as_posix(), json.dumps({"websiteChat": TAG, "private": "hidden"})))
      db.executemany("INSERT INTO session_message VALUES (?, ?, ?, ?, ?, ?)", [
        (CHAT, "agent", 2, "assistant", 2000, '{"content":"hidden"}'),
        (CHAT, "prompt", 1, "user", 1000, json.dumps({"text": "Hello\n\x1b[31m\u202e!", "files": ["hidden"]})),
        (CHAT, "work", 3, "assistant", 3000, "{}"),
        (CHAT, "internal", 4, "synthetic", 4000, '{"text":"hidden"}'),
      ])
      db.executemany("INSERT INTO session_part VALUES (?, ?, ?, ?, ?)", [
        (CHAT, "agent", 2, "text", '{"text":"second"}'),
        (CHAT, "agent", 0, "reasoning", '{"text":"hidden"}'),
        (CHAT, "agent", 1, "text", '{"text":"first"}'),
        (CHAT, "work", 0, "tool", '{"text":"hidden"}'),
        ("other", "agent", 3, "text", '{"text":"hidden"}'),
      ])
      db.commit()

  def report(self, chat=None, status=0):
    before = self.database.read_bytes()
    with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()) as err:
      self.assertEqual(history.report(self.local, chat), status)
    self.assertEqual(self.database.read_bytes(), before)
    self.assertNotIn("hidden", out.getvalue() + err.getvalue())
    return out.getvalue()

  def test_summary_and_transcript(self):
    rows = self.report().splitlines()
    self.assertEqual(len(rows), 2)
    self.assertEqual(rows[1].split("\t")[1:], [TAG["administrator"], TAG["launchID"], "1", "1", CHAT, "-"])
    self.assertEqual(self.report(CHAT), "user\n  Hello\n  �[31m�!\nassistant\n  first\n  \n  second\n")

  def test_legacy_chat(self):
    with closing(sqlite3.connect(self.database)) as db:
      db.execute("UPDATE session_v2 SET metadata=NULL, directory=?", (str(self.directory).replace("/", "\\"),))
      db.commit()
    self.assertIn("unknown\t" + FOLDER, self.report())

  def test_out_of_scope_and_empty_chats(self):
    with closing(sqlite3.connect(self.database)) as db:
      for index, (directory, parent) in enumerate([
          (self.local / "other" / FOLDER / "Session files", None),
          (self.directory / "extra" / "Session files", None),
          (self.directory, CHAT), (self.directory, None)]):
        chat = "ses_" + str(index) * 48
        db.execute("INSERT INTO session_v2 VALUES (?, ?, ?, ?, NULL, NULL)",
                   (chat, parent, directory.as_posix(), json.dumps({"websiteChat": TAG})))
        if index != 3:
          db.execute("INSERT INTO session_message VALUES (?, 'msg', 0, 'user', 1000, ?)",
                     (chat, '{"text":"hidden"}'))
      db.commit()
    self.assertEqual(len(self.report().splitlines()), 2)
    for index in range(4):
      self.assertEqual(self.report("ses_" + str(index) * 48, status=1), "")
    self.assertEqual(self.report("' OR 1=1 --", status=1), "")

  def fork(self, db, sid, source, target, tag=TAG):
    db.execute("INSERT INTO session_v2 VALUES (?, NULL, ?, ?, ?, ?)",
               (sid, self.directory.as_posix(), json.dumps({"websiteChat": tag}), source,
                json.dumps({"type": "before", "messageID": target})))

  def test_branch_counts_and_displays_only_local_turns(self):
    with closing(sqlite3.connect(self.database)) as db:
      # Create the descendant first. It edits the original inherited prompt.
      self.fork(db, NESTED, FORK, "copy1")
      self.fork(db, FORK, CHAT, "original")
      db.executemany("INSERT INTO session_message VALUES (?, ?, ?, ?, ?, ?)", [
        (CHAT, "original", 20, "user", 5000, '{"text":"second question"}'),
        (FORK, "copy1", 1, "user", 1000, '{"text":"hidden"}'),
        (FORK, "copy2", 2, "assistant", 2000, "{}"),
        # New seq 8 is after the last inherited row, but before original seq 20.
        (FORK, "edit", 8, "user", 6000, '{"text":"edited second question"}'),
        (FORK, "new", 10, "assistant", 7000, "{}"),
        (NESTED, "replace", 3, "user", 8000, '{"text":"revised first question"}'),
      ])
      db.executemany("INSERT INTO session_part VALUES (?, ?, 0, 'text', ?)", [
        (FORK, "copy2", '{"text":"hidden"}'),
        (FORK, "new", '{"text":"fresh reply"}'),
      ])
      db.commit()
    self.assertEqual([line.split("\t")[3:] for line in self.report().splitlines()[1:]], [
      ["1", "0", NESTED, FORK], ["1", "1", FORK, CHAT], ["2", "1", CHAT, "-"]])
    self.assertEqual(self.report(FORK), f"Branched from {CHAT}\nuser\n  edited second question\nassistant\n  fresh reply\n")
    self.assertEqual(self.report(NESTED), f"Branched from {FORK}\nuser\n  revised first question\n")

  def test_unverified_or_empty_forks_stay_hidden(self):
    with closing(sqlite3.connect(self.database)) as db:
      for i, (source, target, tag) in enumerate([
          (CHAT, "prompt", dict(TAG, administrator="d" * 24)),
          (CHAT, "prompt", dict(TAG, launchID="x" * 22)),
          (CHAT, "missing", TAG), (CHAT, "agent", TAG), (CHAT, "prompt", {}),
          (FORK, "prompt", TAG), ("ses_" + "6" * 26, "prompt", TAG)]):
        sid = "ses_" + str(i) * 26
        self.fork(db, sid, source, target, tag)
        db.execute("INSERT INTO session_message VALUES (?, 'msg', 8, 'user', 9000, ?)",
                   (sid, '{"text":"hidden"}'))
      self.fork(db, NESTED, CHAT, "second")
      db.execute("INSERT INTO session_message VALUES (?, 'second', 20, 'user', 5000, '{}')", (CHAT,))
      db.execute("INSERT INTO session_message VALUES (?, 'copy', 1, 'user', 1000, ?)", (NESTED, '{"text":"hidden"}'))
      other = "ses_" + "7" * 26
      self.fork(db, other, CHAT, "prompt")
      db.execute("UPDATE session_v2 SET directory = ? WHERE id = ?",
                 (self.directory.as_posix().replace(FOLDER, "bb" + FOLDER[2:]), other))
      db.execute("INSERT INTO session_message VALUES (?, 'msg', 8, 'user', 9000, ?)", (other, '{"text":"hidden"}'))
      db.commit()
    self.assertEqual(len(self.report().splitlines()), 2)
    self.assertEqual(self.report(NESTED, status=1), "")


if __name__ == "__main__":
  unittest.main()
