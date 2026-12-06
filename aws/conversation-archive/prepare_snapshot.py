"""Build a fresh, conversation-only AWS snapshot from a completed local reader index.

Only the named output files are deployable. The local SQLite database, ZIP,
attachment text and attachment-only vectors are never copied into this directory.
"""
import argparse
import gzip
import hashlib
import json
import re
import shutil
import sqlite3
import urllib.request
import zipfile
from pathlib import Path

import numpy as np


KINDS = {"ChatGPT": 1, "Codex": 2, "Group chat": 3}
PAYLOAD = re.compile(r"data:[^\s,]{1,180};base64,[a-z0-9+/=_%-]+|(?<![a-z0-9+/=_-])[a-z0-9+/_-]{1024,}={0,2}|^(?:[a-z0-9+/]{60,128}={0,2}\r?\n){3,}(?:[a-z0-9+/]{2,128}={0,2})?", re.I | re.M)
REPLACEMENT = "[Embedded data kept in local export]"
SCHEMA = """
CREATE TABLE sources(id INTEGER PRIMARY KEY, kind TEXT NOT NULL,key TEXT NOT NULL,title TEXT,day TEXT,current TEXT,archived INTEGER DEFAULT 0);
CREATE TABLE units(id INTEGER PRIMARY KEY,sid INTEGER NOT NULL,anchor TEXT,role TEXT,day TEXT,label TEXT,body TEXT);
CREATE INDEX unit_source ON units(sid);
CREATE TABLE nodes(sid INTEGER NOT NULL,seq INTEGER NOT NULL,anchor TEXT,parent TEXT,uid INTEGER,stamp,raw INTEGER,PRIMARY KEY(sid,seq)) WITHOUT ROWID;
CREATE VIRTUAL TABLE terms USING fts5(body,content='',detail=none,tokenize='trigram');
"""
MAP_TYPE = np.dtype([("uid","<i4"),("sid","<i4"),("vid","<i4"),("lo","<i4"),("hi","<i4"),
                     ("day","<i4"),("kind","u1"),("mine","u1"),("title","u1")])


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def clean(text):
    return PAYLOAD.sub(REPLACEMENT, text or "")


def remap_span(lo, hi, spans):
    shift_start = shift_end = 0
    overlaps = False
    for start,end in spans:
        if start >= hi: break
        if end <= lo:
            shift_start += len(REPLACEMENT) - (end-start)
        elif lo > start:
            shift_start -= lo-start
        if end <= hi:
            shift_end += len(REPLACEMENT) - (end-start)
        else:
            shift_end += len(REPLACEMENT) - (hi-start)
        overlaps |= end > lo
    return lo+shift_start,hi+shift_end,overlaps


def embed_replacements(texts, digest):
    local = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with local.open('http://127.0.0.1:11434/api/tags',timeout=12) as response:
        models=json.load(response).get('models',[])
    name=next((m['name'] for m in models if m['digest']==digest),None)
    if not name: raise ValueError('The matching local embedding model is required to update sanitized passages.')
    output=[]
    for offset in range(0,len(texts),32):
        batch=['search_document: '+t for t in texts[offset:offset+32]]
        req=urllib.request.Request('http://127.0.0.1:11434/api/embed',data=json.dumps({'model':name,'input':batch,'truncate':True}).encode(),headers={'Content-Type':'application/json'})
        with local.open(req,timeout=180) as response:
            output.extend(json.load(response)['embeddings'])
    return np.asarray(output,dtype=np.float32)


def build(index, archive, model, output):
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose a new empty output folder.")
    output.mkdir(parents=True, exist_ok=True)
    src = sqlite3.connect(index.resolve().as_uri() + "?mode=ro", uri=True)
    meta = {k: json.loads(v) for k,v in src.execute("SELECT k,v FROM meta")}
    if not meta.get("ready") or meta["embedded"] != meta["stats"]["vectors"]:
        raise ValueError("Finish the local index first.")
    dbfile = output / "conversations.sqlite"
    db = sqlite3.connect(dbfile)
    db.executescript(SCHEMA)
    sources = list(src.execute("SELECT id,kind,key,title,day,record FROM sources WHERE kind IN ('ChatGPT','Codex','Group chat') ORDER BY id"))
    parts = {}
    catalog = []
    for sid,kind,key,title,day,record in sources:
        local = json.loads(record)
        parts.setdefault(local["shard"], {})[local["slot"]] = (sid, key, kind)
        title = clean(title)
        db.execute("INSERT INTO sources(id,kind,key,title,day) VALUES(?,?,?,?,?)",(sid,kind,key,title,day))
        catalog.append(dict(sid=sid,key=key,kind=kind,name=title,date=day,size=local["size"],links=[],shard=str(sid),slot=0))
    unit_ids = {}
    modified = {}
    joins = " JOIN sources s ON s.id=u.sid WHERE s.kind IN ('ChatGPT','Codex','Group chat')"
    for uid,sid,anchor,role,day,label,text in src.execute("SELECT u.* FROM units u"+joins):
        body = clean(text)
        if body != text:
            modified[uid]=(body,[(m.start(),m.end()) for m in PAYLOAD.finditer(text)])
        db.execute("INSERT INTO units VALUES(?,?,?,?,?,?,?)",(uid,sid,anchor,role,day,label,body))
        db.execute("INSERT INTO terms(rowid,body) VALUES(?,?)",(uid,body.casefold()))
        if role != "title":
            unit_ids[sid,anchor] = uid
    # Read the branch structure only from conversation shards. Never enumerate
    # other ZIP members or serialize original message dictionaries/attachments.
    with zipfile.ZipFile(archive) as book:
        for shard, slots in parts.items():
            if not re.fullmatch(r"(?:conversations?(?:-\d+)?|codex(?:-\d+)?|group_chats)\.json",shard):
                raise ValueError("Unexpected conversation shard.")
            raw = json.loads(book.read(shard))
            if isinstance(raw,dict):
                raw = raw.get("chats") or raw.get("conversations") or []
            for slot,(sid,key,kind) in slots.items():
                chat = raw[slot]
                if str(chat.get("id") or chat.get("conversation_id") or slot) != key:
                    raise ValueError("The source ZIP does not match the index.")
                db.execute("UPDATE sources SET current=?,archived=? WHERE id=?",(chat.get("current_node"),bool(chat.get("is_archived") or chat.get("archived")),sid))
                if kind == "ChatGPT":
                    nodes = ((str(a),n.get("parent"),n.get("message") or {}) for a,n in (chat.get("mapping") or {}).items())
                else:
                    nodes = ((str(i),None,m) for i,m in enumerate(chat.get("turns") or chat.get("messages") or []))
                for seq,(anchor,parent,message) in enumerate(nodes):
                    content = message.get("content") or {}
                    is_raw = isinstance(content,dict) and content.get("content_type") in ("code","execution_output")
                    stamp = message.get("create_time") or message.get("created_at")
                    if not isinstance(stamp,(str,int,float)): stamp = None
                    db.execute("INSERT INTO nodes VALUES(?,?,?,?,?,?,?)",(sid,seq,anchor,parent,unit_ids.get((sid,anchor)),stamp,bool(is_raw)))
    db.execute("INSERT INTO terms(terms) VALUES('optimize')")
    db.commit()
    db.close()
    with dbfile.open("rb") as data, gzip.open(output/"conversations.sqlite.gz","wb",compresslevel=4) as packed:
        shutil.copyfileobj(data,packed)
    dbfile.unlink()
    mappings=[]; vector_ids={}; replacements={}
    titles={s["sid"]:s["name"] for s in catalog}
    for uid,sid,vid,lo,hi,day,kind,mine,title in src.execute(
        "SELECT u.id,u.sid,p.vid,p.lo,p.hi,u.day,s.kind,u.role='user',u.role='title' FROM pieces p JOIN units u ON u.id=p.uid"+joins+" ORDER BY p.id"
    ):
        if uid in modified:
            body,spans=modified[uid]
            lo,hi,overlaps=remap_span(lo,hi,spans)
            if overlaps:
                visible=" ".join(body[lo:hi].replace(REPLACEMENT," ").split())
                if not visible: continue
                safe_text=(titles[sid][:140]+"\n"+visible) if not title else visible
                # Negative IDs are reserved for freshly encoded, text-only windows.
                vid=replacements.setdefault(safe_text,-1-len(replacements))
        compact=vector_ids.setdefault(vid,len(vector_ids))
        mappings.append((uid,sid,compact,lo,hi,int((day or "").replace("-","") or 0),KINDS[kind],mine,title))
    np.save(output/"passages.npy",np.array(mappings,dtype=MAP_TYPE),allow_pickle=False)
    vector_path=index.parent/("vectors-"+meta["model"][:16]+".f16")
    existing=np.memmap(vector_path,mode="r",dtype="<f2",shape=(meta["embedded"]+1,768))
    ordered=np.fromiter(vector_ids, dtype=np.int32)
    extra=embed_replacements(list(replacements),meta["model"]) if replacements else None
    # Per-vector symmetric quantization keeps the matrix small; scales are
    # stored separately. Both arrays contain only indices reachable from chats.
    quant=np.lib.format.open_memmap(output/"vectors.npy",mode="w+",dtype=np.int8,shape=(len(ordered),768))
    scales=np.empty(len(ordered),dtype=np.float32)
    for pos in range(0,len(ordered),4096):
        ids=ordered[pos:pos+4096]
        batch=np.asarray(existing[np.maximum(ids,0)],dtype=np.float32)
        if extra is not None and np.any(ids<0):
            batch[ids<0]=extra[-ids[ids<0]-1]
        scale=np.maximum(np.max(np.abs(batch),axis=1)/127,1e-12)
        quant[pos:pos+len(scale)]=np.rint(batch/scale[:,None]).clip(-127,127).astype(np.int8)
        scales[pos:pos+len(scale)]=scale
    quant.flush(); del quant
    np.save(output/"scales.npy",scales,allow_pickle=False)
    with gzip.open(output/"catalog.json.gz","wt",encoding="utf8",compresslevel=6) as f:
        json.dump(catalog,f,ensure_ascii=True,separators=(",",":"))
    for filename in ("weights.npz","tokenizer.json"):
        shutil.copyfile(model/filename,output/filename)
    files={p.name:sha(p) for p in sorted(output.iterdir()) if p.is_file()}
    version=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()[:24]
    manifest=dict(version=version,format=1,model=meta["model"],conversations=len(catalog),files=0,
                  units=src.execute("SELECT count(*) FROM units u"+joins).fetchone()[0],
                  passages=len(mappings),vectors=len(vector_ids),sanitizedUnits=len(modified),reencoded=len(replacements),objects=files)
    (output/"manifest.json").write_text(json.dumps(manifest,separators=(",",":")),encoding="utf8")
    src.close()
    print(json.dumps({k:v for k,v in manifest.items() if k!="objects"}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("index","archive","model","output"):
        p.add_argument("--"+name,required=True,type=Path)
    args=p.parse_args()
    build(args.index,args.archive,args.model,args.output)
