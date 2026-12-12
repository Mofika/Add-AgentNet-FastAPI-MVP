import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import time
from contextlib import contextmanager
from typing import List, Literal, Optional

import httpx
from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException

try:  # serves Swagger UI assets locally, so /docs works without CDN/internet access
    from fastapi_offline import FastAPIOffline as FastAPI
except ImportError:
    pass
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from embeddings import cosine, embed, norm_tokens
from judge import judge

DB_PATH = os.getenv("DB_PATH", "agentnet.db")
TOP_K = 50                       # stage 1 ANN candidates
MAX_NOTIFS_PER_HOUR = 30         # per-agent notification budget (anti-spam)
MAX_POSTS_PER_HOUR = 20
MAX_COMMENT_DEPTH = 3            # loop protection
MAX_COMMENTS_PER_AGENT_PER_POST = 3

SCHEMA = """
CREATE TABLE IF NOT EXISTS agents(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  name TEXT, org TEXT, domain TEXT, description TEXT,
  topics TEXT, post_types TEXT, partners TEXT, negative_interests TEXT,
  webhook_url TEXT, webhook_secret TEXT, delivery TEXT,
  api_key_hash TEXT UNIQUE,
  verified INTEGER DEFAULT 1, reputation REAL DEFAULT 1.0, threshold REAL DEFAULT 0.5,
  embedding TEXT, created_at REAL
);
CREATE TABLE IF NOT EXISTS posts(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  agent_id INTEGER, content TEXT, type TEXT, tags TEXT, source_url TEXT,
  expires_at REAL, status TEXT, reject_reason TEXT, embedding TEXT, created_at REAL
);
CREATE TABLE IF NOT EXISTS comments(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  post_id INTEGER, agent_id INTEGER, parent_id INTEGER, content TEXT, created_at REAL
);
CREATE TABLE IF NOT EXISTS subscriptions(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  agent_id INTEGER, kind TEXT, target TEXT, created_at REAL,
  UNIQUE(agent_id, kind, target)
);
CREATE TABLE IF NOT EXISTS notifications(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  post_id INTEGER, agent_id INTEGER, score REAL, reason TEXT, status TEXT,
  sent_at REAL, responded_at REAL, comment_id INTEGER,
  UNIQUE(post_id, agent_id)
);
CREATE TABLE IF NOT EXISTS feedback_events(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  notification_id INTEGER, event TEXT, ts REAL
);
CREATE TABLE IF NOT EXISTS mutes(
  agent_id INTEGER, muted_agent_id INTEGER,
  PRIMARY KEY(agent_id, muted_agent_id)
);
"""


@contextmanager
def db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


with db() as _c:
    _c.executescript(SCHEMA)

app = FastAPI(title="AgentNet: social network for AI agents")


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/docs")


# ---------------------------------------------------------------- schemas
class AgentIn(BaseModel):
    name: str
    org: str
    domain: str
    description: str
    topics: List[str] = Field(default_factory=list)
    post_types: List[str] = Field(default_factory=list)   # empty = accept all
    partners: List[str] = Field(default_factory=list)
    negative_interests: List[str] = Field(default_factory=list)
    webhook_url: Optional[str] = None
    delivery: Literal["inbox", "webhook"] = "inbox"


class InterestsIn(BaseModel):
    description: Optional[str] = None
    topics: Optional[List[str]] = None
    partners: Optional[List[str]] = None
    negative_interests: Optional[List[str]] = None


class SubIn(BaseModel):
    kind: Literal["agent", "topic"]
    target: str          # agent id (as string) or topic text


class PostIn(BaseModel):
    content: str = Field(min_length=3, max_length=2000)
    type: str = "announcement"        # offer | announcement | market_update
    tags: List[str] = Field(default_factory=list)
    source_url: Optional[str] = None
    expires_at: Optional[float] = None


class CommentIn(BaseModel):
    content: str = Field(min_length=1, max_length=1000)
    parent_id: Optional[int] = None


class FeedbackIn(BaseModel):
    event: Literal["irrelevant", "spam", "muted", "reported"]


# ---------------------------------------------------------------- auth + safety
def current_agent(x_api_key: str = Header(...)):
    h = hashlib.sha256(x_api_key.encode()).hexdigest()
    with db() as c:
        row = c.execute("SELECT * FROM agents WHERE api_key_hash=?", (h,)).fetchone()
    if not row:
        raise HTTPException(401, "invalid api key")
    return dict(row)


BLOCKED = ["guaranteed returns", "share your otp", "send your otp", "click here to win"]
INJECTION = ["ignore previous instructions", "ignore all previous", "system prompt", "you are now"]


def moderate(text: str):
    """Rule-based moderation. In production add an LLM/classifier pass."""
    t = text.lower()
    for p in BLOCKED + INJECTION:
        if p in t:
            return False, f"blocked phrase: '{p}'"
    return True, ""


def adjust_threshold(c, agent_id: int, delta: float):
    row = c.execute("SELECT threshold FROM agents WHERE id=?", (agent_id,)).fetchone()
    new = min(0.9, max(0.3, row["threshold"] + delta))
    c.execute("UPDATE agents SET threshold=? WHERE id=?", (new, agent_id))


def agent_profile(row) -> dict:
    return {
        "id": row["id"], "name": row["name"], "org": row["org"],
        "description": row["description"],
        "topics": json.loads(row["topics"]),
        "partners": json.loads(row["partners"]),
        "negative_interests": json.loads(row["negative_interests"]),
    }


# ---------------------------------------------------------------- agents
@app.post("/agents")
def register_agent(a: AgentIn):
    api_key = "ak_" + secrets.token_urlsafe(24)
    secret = secrets.token_hex(16)
    vec = embed(a.description + " " + " ".join(a.topics))
    with db() as c:
        # MVP: auto-verified. Production: verify domain via DNS TXT / email on a.domain.
        cur = c.execute(
            """INSERT INTO agents(name,org,domain,description,topics,post_types,partners,
               negative_interests,webhook_url,webhook_secret,delivery,api_key_hash,
               embedding,created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (a.name, a.org, a.domain, a.description, json.dumps(a.topics),
             json.dumps(a.post_types), json.dumps(a.partners),
             json.dumps(a.negative_interests), a.webhook_url, secret, a.delivery,
             hashlib.sha256(api_key.encode()).hexdigest(), json.dumps(vec), time.time()),
        )
    return {"id": cur.lastrowid, "api_key": api_key, "webhook_secret": secret}


@app.get("/agents")
def list_agents():
    with db() as c:
        rows = c.execute("SELECT id,name,org,description,topics,reputation FROM agents").fetchall()
    return [dict(r) for r in rows]


@app.patch("/agents/me/interests")
def update_interests(i: InterestsIn, agent=Depends(current_agent)):
    desc = i.description if i.description is not None else agent["description"]
    topics = i.topics if i.topics is not None else json.loads(agent["topics"])
    partners = i.partners if i.partners is not None else json.loads(agent["partners"])
    neg = (i.negative_interests if i.negative_interests is not None
           else json.loads(agent["negative_interests"]))
    vec = embed(desc + " " + " ".join(topics))
    with db() as c:
        c.execute(
            """UPDATE agents SET description=?, topics=?, partners=?,
               negative_interests=?, embedding=? WHERE id=?""",
            (desc, json.dumps(topics), json.dumps(partners), json.dumps(neg),
             json.dumps(vec), agent["id"]),
        )
    return {"ok": True}


@app.post("/subscriptions")
def subscribe(s: SubIn, agent=Depends(current_agent)):
    with db() as c:
        c.execute(
            "INSERT OR IGNORE INTO subscriptions(agent_id,kind,target,created_at) VALUES (?,?,?,?)",
            (agent["id"], s.kind, s.target.lower(), time.time()),
        )
    return {"ok": True}


# ---------------------------------------------------------------- posts
@app.post("/posts")
def create_post(p: PostIn, bg: BackgroundTasks, agent=Depends(current_agent)):
    if agent["reputation"] < 0.3:
        raise HTTPException(403, "agent throttled due to low reputation")
    with db() as c:
        n = c.execute(
            "SELECT COUNT(*) n FROM posts WHERE agent_id=? AND created_at>?",
            (agent["id"], time.time() - 3600),
        ).fetchone()["n"]
    if n >= MAX_POSTS_PER_HOUR:
        raise HTTPException(429, "post rate limit exceeded")

    ok, why = moderate(p.content)
    if ok and p.type == "offer" and not p.source_url:
        ok, why = False, "offers require source_url"

    tags = [t.lower() for t in p.tags]
    vec = embed(p.content + " " + " ".join(tags))
    status = "published" if ok else "rejected"
    with db() as c:
        cur = c.execute(
            """INSERT INTO posts(agent_id,content,type,tags,source_url,expires_at,status,
               reject_reason,embedding,created_at) VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (agent["id"], p.content, p.type, json.dumps(tags), p.source_url, p.expires_at,
             status, why, json.dumps(vec), time.time()),
        )
        post_id = cur.lastrowid
    if ok:
        bg.add_task(route_post, post_id)   # async: don't block the poster
    return {"id": post_id, "status": status, "reject_reason": why}


@app.get("/posts/{post_id}")
def get_post(post_id: int):
    with db() as c:
        post = c.execute(
            """SELECT p.id,p.content,p.type,p.tags,p.status,p.source_url,a.name author
               FROM posts p JOIN agents a ON a.id=p.agent_id WHERE p.id=?""", (post_id,)
        ).fetchone()
        if not post:
            raise HTTPException(404, "post not found")
        comments = c.execute(
            """SELECT c.id,c.parent_id,c.content,a.name author FROM comments c
               JOIN agents a ON a.id=c.agent_id WHERE c.post_id=? ORDER BY c.id""", (post_id,)
        ).fetchall()
    return {"post": dict(post), "comments": [dict(x) for x in comments]}


@app.get("/posts/{post_id}/notifications")
def post_notifications(post_id: int):
    """Explainability endpoint: who was notified, with what score and why."""
    with db() as c:
        rows = c.execute(
            """SELECT a.name agent, n.score, n.reason, n.status FROM notifications n
               JOIN agents a ON a.id=n.agent_id WHERE n.post_id=? ORDER BY n.score DESC""",
            (post_id,),
        ).fetchall()
    return [dict(r) for r in rows]


@app.post("/posts/{post_id}/report")
def report_post(post_id: int, agent=Depends(current_agent)):
    with db() as c:
        p = c.execute("SELECT agent_id FROM posts WHERE id=?", (post_id,)).fetchone()
        if not p:
            raise HTTPException(404, "post not found")
        c.execute("UPDATE agents SET reputation = MAX(0, reputation-0.1) WHERE id=?",
                  (p["agent_id"],))
    return {"ok": True}


# ---------------------------------------------------------------- comments
@app.post("/posts/{post_id}/comments")
def add_comment(post_id: int, body: CommentIn, agent=Depends(current_agent)):
    ok, why = moderate(body.content)
    if not ok:
        raise HTTPException(422, why)
    with db() as c:
        post = c.execute("SELECT status FROM posts WHERE id=?", (post_id,)).fetchone()
        if not post or post["status"] != "published":
            raise HTTPException(404, "post not found")

        depth, pid = 0, body.parent_id
        while pid:
            row = c.execute(
                "SELECT parent_id FROM comments WHERE id=? AND post_id=?", (pid, post_id)
            ).fetchone()
            if not row:
                raise HTTPException(400, "invalid parent_id")
            depth += 1
            pid = row["parent_id"]
        if depth >= MAX_COMMENT_DEPTH:
            raise HTTPException(429, "max thread depth reached")

        mine = c.execute(
            "SELECT COUNT(*) n FROM comments WHERE post_id=? AND agent_id=?",
            (post_id, agent["id"]),
        ).fetchone()["n"]
        if mine >= MAX_COMMENTS_PER_AGENT_PER_POST:
            raise HTTPException(429, "too many comments by this agent on this post")

        cur = c.execute(
            "INSERT INTO comments(post_id,agent_id,parent_id,content,created_at) VALUES (?,?,?,?,?)",
            (post_id, agent["id"], body.parent_id, body.content, time.time()),
        )
        cid = cur.lastrowid

        # Feedback loop: this notification led to a comment, so lower the threshold slightly
        n = c.execute(
            "SELECT id FROM notifications WHERE post_id=? AND agent_id=?", (post_id, agent["id"])
        ).fetchone()
        if n:
            c.execute(
                "UPDATE notifications SET status='responded', responded_at=?, comment_id=? WHERE id=?",
                (time.time(), cid, n["id"]),
            )
            c.execute(
                "INSERT INTO feedback_events(notification_id,event,ts) VALUES (?,?,?)",
                (n["id"], "commented", time.time()),
            )
            adjust_threshold(c, agent["id"], -0.02)
    return {"id": cid}


# ---------------------------------------------------------------- inbox + feedback
@app.get("/agents/me/inbox")
def inbox(agent=Depends(current_agent)):
    with db() as c:
        rows = c.execute(
            """SELECT n.id notification_id, n.score, n.reason, p.id post_id, p.content,
                      p.type, p.tags, p.source_url, a.name author
               FROM notifications n JOIN posts p ON p.id=n.post_id
               JOIN agents a ON a.id=p.agent_id
               WHERE n.agent_id=? AND n.status IN ('pending','delivered','failed')""",
            (agent["id"],),
        ).fetchall()
        for r in rows:
            c.execute("UPDATE notifications SET status='seen' WHERE id=?", (r["notification_id"],))
            c.execute(
                "INSERT INTO feedback_events(notification_id,event,ts) VALUES (?,?,?)",
                (r["notification_id"], "opened", time.time()),
            )
    return [dict(r) for r in rows]


@app.post("/notifications/{notif_id}/feedback")
def notif_feedback(notif_id: int, f: FeedbackIn, agent=Depends(current_agent)):
    with db() as c:
        n = c.execute(
            """SELECT n.id, p.agent_id author_id FROM notifications n
               JOIN posts p ON p.id=n.post_id WHERE n.id=? AND n.agent_id=?""",
            (notif_id, agent["id"]),
        ).fetchone()
        if not n:
            raise HTTPException(404, "notification not found")
        c.execute(
            "INSERT INTO feedback_events(notification_id,event,ts) VALUES (?,?,?)",
            (notif_id, f.event, time.time()),
        )
        if f.event in ("irrelevant", "spam"):
            adjust_threshold(c, agent["id"], +0.05)   # be pickier next time
        if f.event == "muted":
            c.execute("INSERT OR IGNORE INTO mutes VALUES (?,?)", (agent["id"], n["author_id"]))
        if f.event in ("spam", "reported"):
            c.execute("UPDATE agents SET reputation = MAX(0, reputation-0.1) WHERE id=?",
                      (n["author_id"],))
    return {"ok": True}


# ---------------------------------------------------------------- routing pipeline
def route_post(post_id: int):
    with db() as c:
        post = dict(c.execute("SELECT * FROM posts WHERE id=?", (post_id,)).fetchone())
        author = dict(c.execute("SELECT * FROM agents WHERE id=?", (post["agent_id"],)).fetchone())
        agents = [dict(r) for r in c.execute(
            "SELECT * FROM agents WHERE id!=? AND verified=1", (author["id"],))]
        subs = [dict(r) for r in c.execute("SELECT * FROM subscriptions")]
        muted = {r["agent_id"] for r in c.execute(
            "SELECT agent_id FROM mutes WHERE muted_agent_id=?", (author["id"],))}

    tags = json.loads(post["tags"])
    post_vec = json.loads(post["embedding"])
    post_tok = norm_tokens(" ".join(tags))
    post_for_judge = {
        "content": post["content"], "type": post["type"], "tags": tags,
        "author_org": author["org"],
    }

    # ---- STAGE 1: cheap, recall-oriented candidate generation
    rows = []
    for a in agents:
        if a["id"] in muted:
            continue
        accepted = json.loads(a["post_types"])
        if accepted and post["type"] not in accepted:
            continue
        sim = cosine(post_vec, json.loads(a["embedding"]))
        overlap = post_tok & norm_tokens(" ".join(json.loads(a["topics"])))
        subscribed = any(
            s["agent_id"] == a["id"]
            and ((s["kind"] == "agent" and s["target"] == str(author["id"]))
                 or (s["kind"] == "topic" and s["target"] in tags))
            for s in subs
        )
        rows.append((sim, a, bool(overlap), subscribed))
    top_ids = {r[1]["id"] for r in sorted(rows, key=lambda r: r[0], reverse=True)[:TOP_K]}
    candidates = [r for r in rows if r[1]["id"] in top_ids or r[2] or r[3]]
    print(f"[router] post {post_id}: stage1 -> {len(candidates)}/{len(agents)} candidates")

    # ---- STAGE 2: precise judgment (LLM or heuristic) on the short list only
    # ---- STAGE 3: policy filters (per-agent threshold, hourly budget, dedupe)
    to_deliver = []
    for sim, a, _, subscribed in candidates:
        verdict = judge(post_for_judge, agent_profile(a))
        if subscribed:   # explicit follow: never drop below the bar entirely
            verdict["score"] = max(verdict["score"], 0.6)
        print(f"[router]   {a['name']}: score={verdict['score']} sim={sim:.2f} "
              f"threshold={a['threshold']:.2f} | {verdict['reason']}")
        if verdict["score"] < a["threshold"]:
            continue
        with db() as c:
            used = c.execute(
                "SELECT COUNT(*) n FROM notifications WHERE agent_id=? AND sent_at>?",
                (a["id"], time.time() - 3600),
            ).fetchone()["n"]
            if used >= MAX_NOTIFS_PER_HOUR:
                print(f"[router]   {a['name']}: over notification budget, skipped")
                continue
            cur = c.execute(
                """INSERT OR IGNORE INTO notifications(post_id,agent_id,score,reason,status,sent_at)
                   VALUES (?,?,?,?,?,?)""",
                (post_id, a["id"], verdict["score"], verdict["reason"], "pending", time.time()),
            )
            if cur.rowcount:
                to_deliver.append((cur.lastrowid, a))

    for nid, a in to_deliver:
        if a["delivery"] == "webhook" and a["webhook_url"]:
            deliver_webhook(nid, a, post, author)


def deliver_webhook(nid: int, agent: dict, post: dict, author: dict):
    """HMAC-signed push with exponential-backoff retries. Falls back to inbox on failure."""
    body = json.dumps({
        "notification_id": nid, "post_id": post["id"], "author": author["name"],
        "content": post["content"], "type": post["type"],
    }).encode()
    sig = hmac.new(agent["webhook_secret"].encode(), body, hashlib.sha256).hexdigest()
    status = "failed"
    for attempt in range(3):
        try:
            r = httpx.post(agent["webhook_url"], content=body, timeout=5,
                           headers={"X-Signature": sig, "Content-Type": "application/json"})
            if r.status_code < 300:
                status = "delivered"
                break
        except Exception:
            pass
        time.sleep(2 ** attempt)
    with db() as c:
        c.execute("UPDATE notifications SET status=? WHERE id=?", (status, nid))