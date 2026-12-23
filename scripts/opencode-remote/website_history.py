"""Read the PC's website-only OpenCode history without making a second copy."""

import argparse
from contextlib import closing
from datetime import datetime, timezone
from itertools import groupby
import json
import os
from pathlib import Path
import re
import sqlite3
import sys


CHAT = re.compile(r"ses_[0-9a-f]{48}")
BRANCH = re.compile(r"ses_[0-9a-f]{12}[A-Za-z0-9]{14}")
RUN = r"([0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12})"


def identity(metadata, folder):
  try:
    tag = json.loads(metadata or "{}")["websiteChat"]
    if (tag["version"] == 1 and re.fullmatch(r"[0-9a-f]{24}", tag["administrator"])
        and re.fullmatch(r"[A-Za-z0-9_-]{22}", tag["launchID"])):
      return tag["administrator"], tag["launchID"]
  except (ValueError, KeyError, TypeError):
    pass
  # Older website sessions have a unique folder but no administrator tag.
  return "unknown", folder


def inherited_through(db, source, boundary):
  try:
    cut = json.loads(boundary)
    if cut["type"] != "before" or not isinstance(cut["messageID"], str):
      return None
  except (ValueError, KeyError, TypeError):
    return None
  # OpenCode copies the prefix with new IDs but unchanged event sequences.
  # Gaps are normal. The new branch resumes after the last *copied* sequence.
  row = db.execute("""
    SELECT coalesce((SELECT max(seq) FROM session_message
      WHERE session_id = original.session_id AND seq < original.seq), -1)
    FROM session_message original WHERE original.session_id = ?
      AND original.id = ? AND original.type = 'user'
  """, (source, cut["messageID"])).fetchone()
  return row[0] if row else None


def website_chats(db, root):
  directory = re.compile(re.escape(root.as_posix()) + "/" + RUN + "/Session files", re.I)
  rows = db.execute("""
    SELECT id, directory, metadata, fork_session_id, fork_boundary FROM session_v2
    WHERE parent_id IS NULL AND directory LIKE '%Session files'
  """)
  verified = {}
  pending = {}
  for session_id, path, metadata, source, boundary in rows:
    match = directory.fullmatch(path.replace("\\", "/"))
    if not match:
      continue
    scope = (match[1].lower(), *identity(metadata, match[1]))
    if CHAT.fullmatch(session_id) and source is None and boundary is None:
      verified[session_id] = (scope, -1, None)
    elif BRANCH.fullmatch(session_id) and source and scope[1] != "unknown":
      pending[session_id] = (scope, source, boundary)
  # A native fork ID is accepted only via a verified chain with the same
  # administrator, launch and workspace. Orphaned and cyclic links stay out.
  while pending:
    ready = [sid for sid, (_, source, _) in pending.items() if source in verified]
    if not ready:
      break
    for sid in ready:
      scope, source, boundary = pending.pop(sid)
      if scope != verified[source][0]:
        continue
      cutoff = inherited_through(db, source, boundary)
      if cutoff is not None:
        verified[sid] = (scope, cutoff, source)
  return verified


def conversations(db, root, chat):
  for session_id, ((_, admin, run), cutoff, source) in website_chats(db, root).items():
    if chat is not None and session_id != chat:
      continue
    # Count each visible assistant turn once even if it has several text parts.
    updated, users, replies = db.execute("""
      SELECT max(m.time_updated), sum(m.type = 'user'), sum(m.type = 'assistant')
      FROM session_message m WHERE m.session_id = ? AND m.seq > ? AND
        (m.type = 'user' OR (m.type = 'assistant' AND EXISTS (
          SELECT 1 FROM session_part p WHERE p.session_id = m.session_id
            AND p.message_id = m.id AND p.type = 'text')))
    """, (session_id, cutoff)).fetchone()
    if users:
      yield updated, admin, run, users, replies, session_id, source or "-", cutoff


def transcript(db, chat, cutoff):
  # Never print raw message objects, attachments, internal reasoning or tools.
  rows = db.execute("""
    SELECT m.id, m.type, CASE WHEN m.type = 'user' THEN m.data ELSE p.data END
    FROM session_message m LEFT JOIN session_part p ON m.type = 'assistant'
      AND p.session_id = m.session_id AND p.message_id = m.id AND p.type = 'text'
    WHERE m.session_id = ? AND m.seq > ? AND (m.type = 'user' OR p.message_id IS NOT NULL)
    ORDER BY m.seq, p.ordinal
  """, (chat, cutoff))
  for (_, role), parts in groupby(rows, key=lambda row: row[:2]):
    values = (json.loads(part[2]) for part in parts)
    text = "\n\n".join(v["text"] for v in values if isinstance(v, dict) and isinstance(v.get("text"), str))
    if text:
      # Indent continuations and neutralize ANSI, bidi and terminal controls.
      clean = "".join(c if c == "\n" or c.isprintable() else "�" for c in text.replace("\r\n", "\n").expandtabs(2))
      print(role + "\n  " + clean.replace("\n", "\n  "))


def report(local, chat=None):
  database = local / "OpenCode/Profile/data/opencode/opencode.db"
  root = local / "OpenCode Remote/workspaces"
  with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
    db.execute("PRAGMA query_only = ON")
    db.execute("PRAGMA trusted_schema = OFF")
    db.execute("BEGIN")
    rows = sorted(conversations(db, root, chat), reverse=True)
    if chat is not None:
      if not rows:
        print("Website chat not found.", file=sys.stderr)
        return 1
      source, cutoff = rows[0][-2:]
      if source != "-":
        print("Branched from", source)
      transcript(db, chat, cutoff)
    else:
      print("Last message (local)\tAdministrator\tRun\tUser\tAssistant\tChat\tBranched from")
      for updated, *fields, _ in rows:
        local_time = datetime.fromtimestamp(updated / 1000, timezone.utc).astimezone()
        print(local_time.isoformat(timespec="seconds"), *fields, sep="\t")
    return 0


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--chat", metavar="ID", help="Show sent text for one listed website chat.")
  args = parser.parse_args()
  try:
    return report(Path(os.environ["LOCALAPPDATA"]), args.chat)
  except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, OverflowError):
    print("Cannot read the local OpenCode history. Check the PC profile and database version.", file=sys.stderr)
    return 1


if __name__ == "__main__":
  # PowerShell redirection may default to a legacy code page.
  sys.stdout.reconfigure(encoding="utf-8", errors="replace")
  sys.exit(main())
