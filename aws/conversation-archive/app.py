"""Read one immutable conversation snapshot through an IAM-authenticated Lambda function URL."""
import base64
import binascii
import datetime
import functools
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import tempfile
import time
from collections import OrderedDict
from contextlib import closing, contextmanager
from pathlib import Path

try:
    from pysqlite3 import dbapi2 as sqlite3
except ImportError:
    import sqlite3


OBJECTS = {
    "catalog.json.gz", "conversations.sqlite.gz", "passages.npy", "vectors.npy",
    "scales.npy", "tokenizer.json", "weights.npz",
}
COUNTS = ("conversations", "files", "units", "passages", "vectors")
KINDS = {"ChatGPT": 1, "Codex": 2, "Group chat": 3}
NAME = "Conversation archive"
PAGE_SIZE = 30
THEME_LIMIT = 80
NODE_PAGE = 250
NODE_PAGE_CHARS = 1_500_000
HEADERS = {"Content-Type": "application/json; charset=utf-8", "Cache-Control": "private, no-store",
           "X-Content-Type-Options": "nosniff", "X-Robots-Tag": "noindex, nofollow"}
COLS = "u.id,u.sid,u.role,u.day,u.label,u.anchor,u.body,s.kind,s.key,s.title"
JOINS = " FROM units u JOIN sources s ON s.id=u.sid "
STOPS = {"what", "where", "when", "with", "from", "that", "about", "which", "were", "using"}


class RequestError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def json_text(value):
    # ASCII escapes preserve any original lone surrogates and make response byte sizes predictable.
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"), allow_nan=False)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def atomic_output(path):
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        yield temporary
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class Snapshot:
    def __init__(self, download, cache_root):
        small = io.BytesIO()
        download("manifest.json", small)
        if small.tell() > 65_536:
            raise RuntimeError("Invalid snapshot manifest.")
        self.manifest = json.loads(small.getvalue())
        objects = self.manifest.get("objects", {})
        version = hashlib.sha256(json.dumps(objects, sort_keys=True).encode()).hexdigest()[:24]
        if (self.manifest.get("format") != 1 or set(objects) != OBJECTS
                or any(not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest)
                       for digest in objects.values())
                or version != self.manifest.get("version")
                or any(type(self.manifest.get(k)) is not int or self.manifest[k] < 0 for k in COUNTS)):
            raise RuntimeError("Invalid snapshot manifest.")
        self.identity = version
        self.download = download
        self.cache = Path(cache_root) / version
        self.cache.mkdir(parents=True, exist_ok=True)
        self.verified = set()
        self.search_cache = OrderedDict()
        self.message_cache = OrderedDict()
        self.search_prepared = False

    def file(self, name):
        digest = self.manifest["objects"][name]
        path = self.cache / name
        if name in self.verified:
            return path
        if not path.is_file() or sha256(path) != digest:
            with atomic_output(path) as temporary:
                with temporary.open("wb") as stream:
                    self.download(name, stream)
                if sha256(temporary) != digest:
                    raise RuntimeError("Snapshot integrity check failed.")
        self.verified.add(name)
        return path

    @functools.cached_property
    def database(self):
        # An extracted database appears under this content-addressed directory only after a
        # fully verified gzip has been inflated, CRC-checked, closed, and atomically promoted.
        path = self.cache / "conversations.sqlite"
        if not path.exists():
            with atomic_output(path) as temporary:
                with gzip.open(self.file("conversations.sqlite.gz"), "rb") as source, temporary.open("wb") as out:
                    shutil.copyfileobj(source, out, 1024 * 1024)
        return path

    def connect(self):
        return closing(sqlite3.connect(self.database.resolve().as_uri() + "?mode=ro&immutable=1", uri=True))

    @functools.cached_property
    def library(self):
        with gzip.open(self.file("catalog.json.gz"), "rt", encoding="utf8") as stream:
            chats = json.load(stream)
        if len(chats) != self.manifest["conversations"]:
            raise RuntimeError("Incomplete conversation catalog.")
        return dict(identity=self.identity, name=NAME, files=[], chats=chats)

    def status(self):
        return dict(identity=self.identity, name=NAME, ready=True, lexical=True, acceleratedExact=True,
                    phase="Ready", error="", embedded=self.manifest["vectors"], model=self.manifest["model"],
                    stats={key: self.manifest[key] for key in COUNTS})

    @functools.cached_property
    def encoder(self):
        from encoder import Encoder
        return Encoder(self.file("weights.npz"), self.file("tokenizer.json"))

    @functools.cached_property
    def matrices(self):
        import numpy as np
        vectors, scales, passages = (np.load(self.file(name), mmap_mode="r", allow_pickle=False)
                                    for name in ("vectors.npy", "scales.npy", "passages.npy"))
        expected = self.manifest["vectors"]
        if (vectors.shape != (expected, 768) or vectors.dtype != np.int8 or scales.shape != (expected,)
                or scales.dtype != np.float32 or passages.shape != (self.manifest["passages"],)
                or passages.dtype.names != ("uid", "sid", "vid", "lo", "hi", "day", "kind", "mine", "title")):
            raise RuntimeError("Inconsistent snapshot arrays.")
        return vectors, scales, passages

    def warmup(self):
        if not self.search_prepared:
            import numpy as np
            with self.connect() as db:
                db.execute("SELECT 1 FROM units LIMIT 1").fetchone()
            query = self.encoder.encode("warmup")
            vectors, _, _ = self.matrices
            np.matmul(vectors[:1], query, dtype=np.float32)
            self.search_prepared = True
        return {"ready": True}

    def context(self, uid, lo, hi):
        with self.connect() as db:
            row = db.execute("SELECT label,anchor,body FROM units WHERE id=?", (uid,)).fetchone()
        if row is None:
            raise RequestError(404, "This passage is unavailable.")
        label, anchor, body = row
        lo = min(len(body), lo)
        hi = max(lo, min(len(body), hi))
        start = max(0, lo - 1400)
        end = min(len(body), max(hi + 1500, lo + 2000))
        return dict(label=label, anchor=anchor, leading=body[start:lo], matched=body[lo:hi],
                    trailing=body[hi:end], before=start > 0, after=end < len(body), length=len(body))

    def conversation(self, sid, cursor):
        with self.connect() as db:
            source = db.execute("SELECT current,archived FROM sources WHERE id=?", (sid,)).fetchone()
            if source is None:
                raise RequestError(404, "This conversation is unavailable.")
            query = """SELECT n.seq,n.anchor,n.parent,u.role,n.stamp,u.body,n.raw FROM nodes n
                       LEFT JOIN units u ON u.id=n.uid WHERE n.sid=? AND n.seq>=? ORDER BY n.seq LIMIT ?"""
            rows, size, following = [], 0, None
            for seq, anchor, parent, role, stamp, body, raw in db.execute(query, (sid, cursor, NODE_PAGE + 1)):
                row = [anchor, parent, role, stamp, body, bool(raw)]
                size += len(json_text(row))
                if rows and (len(rows) == NODE_PAGE or size > NODE_PAGE_CHARS):
                    following = seq
                    break
                rows.append(row)
        return dict(current=source[0], archived=bool(source[1]), rows=rows, next=following)

    def literal(self, db, phrase, opts):
        needle = phrase.casefold()
        where, args = sql_filters(opts)
        term = grams(needle)
        if term:
            where.append("u.id IN (SELECT rowid FROM terms WHERE terms MATCH ?)")
            args.append(term)
        elif needle.isascii() and phrase.isascii():
            where.append("(instr(lower(u.body),?)>0 OR length(u.body)!=length(CAST(u.body AS BLOB)))")
            args.append(needle)
        condition = " AND ".join(where) or "1"
        query = "SELECT u.id,u.sid,u.role,u.day,u.body" + JOINS + "WHERE " + condition + " ORDER BY u.id"
        hits = {}
        for uid, sid, role, when, body in db.execute(query, args):
            if sid in hits and hits[sid][0]:
                continue
            span = exact_span(body, needle)
            if span:
                hits[sid] = (role != "title", when or "", (uid, *span, "exact"))
        return [v[2] for v in sorted(hits.values(), key=lambda v: v[:2], reverse=True)]

    def message_matches(self, phrase):
        needle = phrase.casefold()
        if needle in self.message_cache:
            self.message_cache.move_to_end(needle)
            return {"sids": self.message_cache[needle]}
        term = grams(needle)
        with self.connect() as db:
            db.create_function("has_folded_phrase", 1, lambda body: needle in (body or "").casefold())
            if term:
                # The sampled trigrams nominate messages. Verify their actual contiguous text.
                sql = """SELECT DISTINCT u.sid FROM units u WHERE u.id IN
                         (SELECT rowid FROM terms WHERE terms MATCH ?) AND u.role!='title'
                         AND has_folded_phrase(u.body) ORDER BY u.sid"""
                args = [term]
            else:
                # A 1–2 character search has no trigram. Stop at the first message per chat.
                condition, args = "has_folded_phrase(u.body)", []
                if needle.isascii() and phrase.isascii():
                    condition = """(instr(lower(u.body),?)>0 OR
                                   (length(u.body)!=length(CAST(u.body AS BLOB)) AND has_folded_phrase(u.body)))"""
                    args = [needle]
                sql = """SELECT s.id FROM sources s WHERE EXISTS (
                         SELECT 1 FROM units u WHERE u.sid=s.id AND u.role!='title' AND """ + condition + ") ORDER BY s.id"
            sids = [sid for sid, in db.execute(sql, args)]
        self.message_cache[needle] = sids
        if len(self.message_cache) > 8:
            self.message_cache.popitem(last=False)
        return {"sids": sids}

    def thematic(self, phrase, opts):
        import numpy as np
        vectors, scales, passages = self.matrices
        query = self.encoder.encode(phrase)
        scores = np.empty(len(scales), dtype=np.float32)
        # Bound float32 conversion to 12 MiB independent of corpus size.
        for start in range(0, len(vectors), 4096):
            stop = min(start + 4096, len(vectors))
            scores[start:stop] = np.matmul(vectors[start:stop], query, dtype=np.float32) * scales[start:stop]
        keep = np.ones(len(passages), dtype=bool)
        if opts["mine"]:
            keep &= (passages["mine"] != 0) & (passages["kind"] != KINDS["Group chat"])
        if opts["kind"]:
            keep &= passages["kind"] == KINDS[opts["kind"]]
        if opts["from"]:
            keep &= passages["day"] >= int(opts["from"].replace("-", ""))
        if opts["to"]:
            keep &= (passages["day"] > 0) & (passages["day"] <= int(opts["to"].replace("-", "")))
        eligible = passages[keep]
        ranked = scores[eligible["vid"]] - 0.06 * eligible["title"]
        picked, seen = [], set()
        for position in np.argsort(-ranked, kind="stable"):
            row = eligible[position]
            sid = int(row["sid"])
            if sid in seen:
                continue
            seen.add(sid)
            picked.append((int(row["uid"]), int(row["lo"]), int(row["hi"]), "theme"))
            if len(picked) == THEME_LIMIT:
                break
        return picked

    def search(self, opts):
        started = time.perf_counter()
        phrase, exact = opts["q"], opts["exact"]
        key = (phrase, exact, opts["kind"], opts["scope"], opts["ext"], opts["mine"], opts["from"], opts["to"])
        cached = key in self.search_cache
        if cached:
            matches, compute = self.search_cache[key]
            self.search_cache.move_to_end(key)
        else:
            if opts["scope"] == "files" or opts["ext"] or opts["kind"] == "File":
                matches = []
            elif exact:
                with self.connect() as db:
                    matches = self.literal(db, phrase, opts)
            else:
                matches = self.thematic(phrase, opts)
            compute = round((time.perf_counter() - started) * 1000)
            self.search_cache[key] = (matches, compute)
            while len(self.search_cache) > 40 or (len(self.search_cache) > 1 and
                    sum(len(item[0]) for item in self.search_cache.values()) > 60_000):
                self.search_cache.popitem(last=False)
        offset = opts["offset"]
        page = matches[offset:offset + PAGE_SIZE]
        hits = []
        if page:
            with self.connect() as db:
                for uid, lo, hi, mode in page:
                    row = db.execute("SELECT " + COLS + JOINS + "WHERE u.id=?", (uid,)).fetchone()
                    if mode == "theme":
                        lo, hi, mode = thematic_span(row[6], lo, hi, phrase)
                    hits.append(result(row, lo, hi, mode))
        count = self.manifest["vectors"]
        return dict(mode="exact" if exact else "theme", phrase=phrase, total=len(matches), hits=hits,
                    offset=offset, capped=not exact and len(matches) == THEME_LIMIT, partial=False,
                    indexed=count, vectorCount=count, engine="Literal text" if exact else "CPU vector comparison",
                    ms=round((time.perf_counter() - started) * 1000), computeMs=compute, cached=cached)


def exact_span(text, needle):
    folded = text.casefold()
    first = folded.find(needle)
    if first < 0:
        return None
    if len(folded) == len(text):
        return first, first + len(needle)
    # Original code points may expand during folding, for example ß or İ.
    offset, start = 0, None
    for i, char in enumerate(text):
        offset += len(char.casefold())
        if start is None and offset > first:
            start = i
        if offset >= first + len(needle):
            return start, i + 1
    return None


def grams(needle):
    if len(needle) < 3 or "\0" in needle:
        return ""
    candidates = list(dict.fromkeys(needle[i:i + 3] for i in range(len(needle) - 2)))
    if len(candidates) > 12:
        candidates = [candidates[i * (len(candidates) - 1) // 11] for i in range(12)]
    return " AND ".join('"' + gram.replace('"', '""') + '"' for gram in candidates)


def sql_filters(opts):
    where, params = [], []
    if opts["kind"]:
        where.append("s.kind=?")
        params.append(opts["kind"])
    if opts["mine"]:
        where.append("u.role='user' AND s.kind IN ('ChatGPT','Codex')")
    for name, comparison in (("from", ">="), ("to", "<=")):
        if opts[name]:
            where.append("u.day!='' AND u.day" + comparison + "?")
            params.append(opts[name])
    return where, params


def thematic_span(body, lo, hi, phrase):
    window = body[lo:hi]
    literal = exact_span(window, phrase.casefold())
    if literal:
        return lo + literal[0], lo + literal[1], "exact"
    terms = set(re.findall(r"\b\w{4,}\b", phrase.casefold())) - STOPS
    if terms:
        lines = re.finditer(r"[^\n.!?]+(?:[.!?]+|$)?", window)
        best_pos, best_count = 0, 0
        for line in lines:
            count = len(terms.intersection(re.findall(r"\w+", line[0].casefold())))
            if count > best_count:
                best_pos, best_count = line.start(), count
        lo += best_pos
    return lo, hi, "theme"


def result(row, lo, hi, mode):
    uid, sid, role, when, label, anchor, body, kind, key, title = row
    exact = mode == "exact"
    left = max(0, lo - 85) if exact else lo
    right = min(len(body), max(left + 275, hi + 70)) if exact else min(hi, lo + 320)
    snippet = body[left:right]
    return dict(uid=uid, sid=sid, role=role, date=when, label=label, anchor=anchor, sourceKind=kind,
                key=key, title=title, snippet=snippet, before=left > 0, after=right < len(body),
                leading=body[left:lo] if exact else "", literal=body[lo:hi] if exact else "",
                trailing=snippet[hi-left:] if exact else "", lo=lo, hi=hi, match=mode)


def integer(value, minimum=0):
    if type(value) is not int or not minimum <= value <= 2_147_483_647:
        raise RequestError(400, "Invalid numeric parameter.")
    return value


def search_options(args):
    q = args.get("q")
    if not isinstance(q, str):
        raise RequestError(400, "Enter a search phrase.")
    q = q.strip()
    quoted = len(q) >= 2 and (q[0], q[-1]) in (('"', '"'), ("“", "”"))
    if quoted:
        q = q[1:-1]
    if not q or len(q) > 1024 or re.search(r"[\ud800-\udfff]", q):
        raise RequestError(400, "Enter a search between 1 and 1,024 characters.")
    scope, kind, ext = args.get("scope", "all"), args.get("kind", ""), args.get("ext", "")
    if scope not in ("all", "chats", "files") or kind not in ("", *KINDS, "File"):
        raise RequestError(400, "Unknown search filter.")
    if not isinstance(ext, str) or (ext and not re.fullmatch(r"[a-z0-9]{1,12}", ext)):
        raise RequestError(400, "Unknown file format.")
    exact, mine = args.get("exact", False), args.get("mine", False)
    if type(exact) is not bool or type(mine) is not bool:
        raise RequestError(400, "Invalid search option.")
    dates = {key: args.get(key, "") for key in ("from", "to")}
    for value in dates.values():
        if not isinstance(value, str) or (value and not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value)):
            raise RequestError(400, "Check the search dates.")
        if value:
            try:
                datetime.date.fromisoformat(value)
            except ValueError:
                raise RequestError(400, "Check the search dates.") from None
    if dates["from"] and dates["to"] and dates["from"] > dates["to"]:
        raise RequestError(400, "The end date precedes the start date.")
    return dict(q=q, exact=exact or quoted, scope=scope, kind=kind, ext=ext, mine=mine,
                offset=integer(args.get("offset", 0)), **dates)


ACTIONS = {
    "status": (), "warmup": (), "library": (), "coverage": (), "messageMatches": ("q",),
    "search": ("q", "scope", "kind", "ext", "mine", "exact", "from", "to", "offset"),
    "context": ("uid", "lo", "hi"), "conversation": ("sid", "cursor"),
}
ACTIONS["results"] = ACTIONS["search"]


def request(event):
    context = event.get("requestContext") or {}
    iam = (context.get("authorizer") or {}).get("iam") or {}
    # Only AWS_IAM may authorize this Function URL.
    if not isinstance(iam, dict) or not iam.get("userArn"):
        raise RequestError(403, "An authorized session is required.")
    if (context.get("http") or {}).get("method") != "POST":
        raise RequestError(405, "Use POST.")
    headers = {str(k).lower(): str(v) for k, v in (event.get("headers") or {}).items()}
    if headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
        raise RequestError(415, "Use a JSON request.")
    body = event.get("body")
    if not isinstance(body, str):
        raise RequestError(400, "Invalid request.")
    if len(body) > 22_000:
        raise RequestError(413, "Request too large.")
    try:
        raw = base64.b64decode(body, validate=True) if event.get("isBase64Encoded") else body.encode("utf8")
    except (ValueError, UnicodeError, binascii.Error):
        raise RequestError(400, "Invalid JSON request.") from None
    return parse_query(raw)


def parse_query(raw):
    """Validate a read-only request after the transport has authenticated the caller."""
    if len(raw) > 16_384:
        raise RequestError(413, "Request too large.")
    try:
        data = json.loads(raw.decode("utf8"))
    except (ValueError, UnicodeError, RecursionError):
        raise RequestError(400, "Invalid JSON request.") from None
    if not isinstance(data, dict):
        raise RequestError(400, "Invalid request.")
    identity = data.pop("snapshot", "")
    if not isinstance(identity, str) or (identity and not re.fullmatch("[a-f0-9]{24}", identity)):
        raise RequestError(400, "Invalid archive version.")
    action = data.pop("action", None)
    if not isinstance(action, str) or action not in ACTIONS or data.keys() - set(ACTIONS[action]):
        raise RequestError(400, "Unknown action or parameter.")
    if action in ("search", "results"):
        data = search_options(data)
    elif action == "messageMatches":
        phrase = data.get("q")
        if not isinstance(phrase, str) or not 1 <= len(phrase) <= 1024 or re.search(r"[\ud800-\udfff]", phrase):
            raise RequestError(400, "Enter a phrase between 1 and 1,024 characters.")
        data = {"phrase": phrase}
    elif action == "context":
        data = dict(uid=integer(data.get("uid"), 1), lo=integer(data.get("lo")), hi=integer(data.get("hi")))
        if data["hi"] < data["lo"] or data["hi"] - data["lo"] > 8192:
            raise RequestError(400, "Invalid excerpt range.")
    elif action == "conversation":
        data = dict(sid=integer(data.get("sid"), 1), cursor=integer(data.get("cursor", 0)))
    return action, data, identity


@functools.lru_cache(maxsize=1)
def active_snapshot():
    import boto3
    release = os.environ["ARCHIVE_RELEASE"]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", release):
        raise RuntimeError("Invalid snapshot release.")
    bucket = os.environ["ARCHIVE_BUCKET"]
    s3 = boto3.client("s3")

    def download(name, output):
        response = s3.get_object(Bucket=bucket, Key=f"snapshots/{release}/{name}")
        with closing(response["Body"]) as stream:
            if name == "manifest.json":
                output.write(stream.read(65_537))
            else:
                shutil.copyfileobj(stream, output, 1024 * 1024)

    cache = Path(tempfile.gettempdir()) / "conversation-archive" / release
    return Snapshot(download, cache)


def response(status, value):
    text = json_text(value)
    if len(text) > 48_000:
        packed = gzip.compress(text.encode("ascii"), compresslevel=4, mtime=0)
        if len(packed) > 4_400_000:
            raise RequestError(413, "This response exceeds the transfer limit.")
        return dict(statusCode=status, headers={**HEADERS, "Content-Encoding": "gzip"}, isBase64Encoded=True,
                    body=base64.b64encode(packed).decode("ascii"))
    return dict(statusCode=status, headers=HEADERS.copy(), isBase64Encoded=False, body=text)


def query(snapshot, action, data, identity):
    # Older AWS-only readers omit the pin. Home-first readers pin every page and excerpt.
    if identity and identity != snapshot.identity:
        raise RequestError(409, "The archive version changed. Reload the reader.")
    if action == "coverage":
        return {}
    if action == "status":
        return snapshot.status()
    if action == "warmup":
        return snapshot.warmup()
    if action == "library":
        return snapshot.library
    if action == "messageMatches":
        return snapshot.message_matches(**data)
    if action == "context":
        return snapshot.context(**data)
    if action == "conversation":
        return snapshot.conversation(**data)
    return snapshot.search(data)


def handler(event, context):
    try:
        action, data, identity = request(event)
        if action == "coverage" and not identity:
            return response(200, {})
        return response(200, query(active_snapshot(), action, data, identity))
    except RequestError as error:
        return response(error.status, {"error": str(error)})
    except Exception as error:
        # Keep per-invocation telemetry useful without emitting messages, titles, keys, or SQL parameters.
        print("Archive operation unavailable:", type(error).__name__, flush=True)
        return response(503, {"error": "The conversation snapshot is temporarily unavailable."})
