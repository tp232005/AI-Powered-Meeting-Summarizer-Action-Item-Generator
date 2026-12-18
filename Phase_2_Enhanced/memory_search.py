"""Search only the authenticated user's records. No shared transcript cache."""
import numpy as np
import requests
from sklearn.feature_extraction.text import TfidfVectorizer

def passages(record):
    analysis = record["analysis"]
    for task in analysis.get("tasks", []):
        yield "Task: " + " | ".join(str(task.get(k,"")) for k in ("task","assignee","deadline","status"))
    for decision in analysis.get("decisions", []):
        yield "Decision: " + str(decision)
    for risk in analysis.get("risks", []):
        yield "Risk: " + str(risk.get("description",""))
    for segment in analysis.get("transcript_segments", []):
        if segment.get("start") and segment.get("end") != "00:00:00":
            yield f"[{segment['start']}–{segment['end']}] {segment['speaker']}: {segment['text']}"
    words = (analysis.get("review_transcript") or record["transcript"]).split()
    for i in range(0,len(words),65):
        yield f"Words {i+1}–{min(i+90,len(words))}: " + " ".join(words[i:i+90])
    yield record["title"]+" "+analysis.get("short_summary","")

def semantic_scores(texts, endpoint, model):
    import faiss
    vectors = []
    for i in range(0,len(texts),32):
        batch = texts[i:i+32]
        response = requests.post(endpoint.rstrip("/")+"/api/embed",
            json={"model":model,"input":batch},timeout=(1, 5))
        response.raise_for_status()
        result = response.json()["embeddings"]
        if len(result) != len(batch):
            raise ValueError("Incomplete embedding response")
        vectors.extend(result)
    matrix = np.ascontiguousarray(vectors,dtype="float32")
    if matrix.ndim != 2 or not matrix.shape[1] or not np.isfinite(matrix).all() or np.any(np.linalg.norm(matrix, axis=1) == 0):
        raise ValueError("Invalid embeddings")
    faiss.normalize_L2(matrix)
    index = faiss.IndexFlatIP(matrix.shape[1])
    index.add(matrix[1:])
    scores, ids = index.search(matrix[:1],len(matrix)-1)
    return scores[0][np.argsort(ids[0])]

def retrieve(kb, query, limit=5, meeting_id=None, semantic=None):
    rows = []
    for record in kb.search_records(meeting_id):
        meta = {k:record[k] for k in ("id","title","date")}
        rows.extend((meta, passage) for passage in passages(record) if passage.strip())
    if not rows:
        return []
    texts = [query]+[r[1] for r in rows]
    try:
        matrix = TfidfVectorizer(stop_words="english", token_pattern=r"(?u)[\w\u0900-\u097f]{2,}", ngram_range=(1,2)).fit_transform(texts)
        scores = (matrix[1:] @ matrix[0].T).toarray().ravel()
    except ValueError:
        scores = np.zeros(len(rows))
    # Preserve vowel signs and combining marks in Indic scripts.
    from meeting_search import normalize
    needle = normalize(query)
    if not needle:
        return []
    for i, (_, passage) in enumerate(rows):
        if needle in normalize(passage):
            scores[i] += 1
    if semantic:
        scores = scores + np.maximum(0, semantic_scores(texts,*semantic)-0.35)
    grouped = {}
    for idx in np.argsort(-scores):
        if scores[idx] <= 0:
            break
        meta, passage = rows[idx]
        if meta["id"] not in grouped and len(grouped)>=limit:
            continue
        evidence = grouped.setdefault(meta["id"],dict(meta,evidence=[]))["evidence"]
        if len(evidence)<3:
            evidence.append(passage[:1200])
    return list(grouped.values())


# Match common meeting vocabulary locally, even with no embedding server.
import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from meeting_search import normalize

_GROUPS = ("task tasks action actions commitments assignments काम कामे",
           "decision decisions decided agree agreed approved approval निर्णय",
           "risks risk blockers blocker issues problems concerns challenges",
           "deadline deadlines due date dates when कधी",
           "owner assignee assigned responsible who कोण",
           "email send sends sent share forward deliver",
           "report reports reporting", "budget spending costs cost funding finance",
           "launch release rollout", "delay delayed postpone postponed",
           "pending open unfinished outstanding", "done completed finished complete",
           "summary summarize recap overview discussed discussion")
_CANON = {w: group.split()[0] for group in _GROUPS for w in group.split()}
_IGNORE = set(ENGLISH_STOP_WORDS) | set("meeting meetings list tell recorded identified made please show work details team items item key main names needs latest mentioned".split())


def concepts(s):
    tokens = re.findall(r"[\w\u0900-\u0963]+", normalize(s))
    return {_CANON.get(w, w) for w in tokens if w in _CANON or w not in _IGNORE}


def local_rank(question, candidates):
    """Rerank grounded hits by meeting vocabulary and latent semantic similarity."""
    from sklearn.decomposition import TruncatedSVD
    from sklearn.metrics.pairwise import cosine_similarity
    if len(candidates) < 2:
        return candidates
    vectorizer = TfidfVectorizer(analyzer=lambda value: sorted(concepts(value)))
    try:
        matrix = vectorizer.fit_transform([c[2] for c in candidates])
        q = vectorizer.transform([question])
        if not q.nnz:
            return candidates
        n = min(matrix.shape)
        if n >= 5:
            model = TruncatedSVD(n_components=min(12, n // 2), random_state=0)
            matrix = model.fit_transform(matrix)
            q = model.transform(q)
        sim = cosine_similarity(q, matrix)[0]
    except (ValueError, np.linalg.LinAlgError):
        return candidates
    # Never promote an unrelated passage on the strength of a projection alone.
    return sorted([(score + float(v) if score > 0 else 0, m, line)
                   for (score, m, line), v in zip(candidates, sim)], key=lambda c: -c[0])


def lookup(kb, question, mid=None, endpoint=None):
    """Score local evidence first. Never block on a generative model."""
    keys = concepts(question)
    raw = set(re.findall(r"[\w\u0900-\u0963]+", normalize(question))) - _IGNORE
    if not keys:
        return [], "Enter a topic, person or question."

    from work_data import now
    from deadlines import resolve
    overdue=bool(keys & {"overdue", "missed"}) and bool(keys & {"deadline", "task", "overdue"})
    if overdue:
        keys.discard("overdue")
        keys.discard("missed")
        keys.add("pending")
    intents = keys & {"decision", "risks", "summary", "task"}
    if not intents and keys & {"deadline", "owner", "pending", "done"}:
        intents = {"task"}
    terms = keys - intents - {"deadline", "owner", "pending", "done"}
    from datetime import timedelta
    last_month = "last month" in normalize(question) or "previous month" in normalize(question)
    month_end = now().date().replace(day=1)
    month_start = (month_end - timedelta(days=1)).replace(day=1)
    if last_month:
        terms -= {"last", "previous", "month"}
    candidates = []
    def add(kind, line):
        if not line or not line.strip():
            return
        words = concepts(line)
        overlap = len(terms & words)
        exact = normalize(question) in normalize(line)
        if not terms and intents and kind not in intents:
            return
        if {"pending", "done"} & keys and kind != "task":
            return
        score = 4 * overlap + 6 * exact + 2 * (kind in intents) + len(keys & words) / max(1, len(words))
        literal = raw.intersection(re.findall(r"[\w\u0900-\u0963]+", normalize(line)))
        score += len(literal) + int(kind == "decision" and "budget" in keys)
        if "owner" in keys and "email" in terms and terms - {"email"} and not (terms - {"email"}) & words:
            score = 0
        if not exact and not overlap and (terms or not intents):
            score = 0
        if score or endpoint:
            candidates.append((score, meta, line[:850]))
    for record in kb.search_records(mid):
        if last_month and not (month_start.isoformat() <= record["date"][:10] < month_end.isoformat()):
            continue
        data = record["analysis"]
        meta = {k:record[k] for k in ("id", "title", "date")}
        for t in data.get("tasks") or []:
            done = t.get("status") in ("completed", "done","complete")
            if overdue:
                from datetime import datetime
                due_at=resolve(t.get("due_date") or t.get("deadline"),datetime.fromisoformat(record["date"]))
                if done or not due_at or due_at.date()>=now().date():
                    continue
            if ("pending" in keys and done) or ("done" in keys and not done):
                continue
            owner = t.get("assignee") or "Unassigned"
            due = t.get("due_date") or t.get("deadline") or "not specified"
            add("task", f"{owner} — {t.get('task', '')} · Due {due} · {t.get('status', 'pending')}")
        for d in data.get("decisions") or []:
            add("decision", str(d))
        for risk in data.get("risks") or []:
            add("risks", risk.get("description", "") if isinstance(risk, dict) else str(risk))
        add("summary", (data.get("original_summaries") or data).get("short_summary"))
        for line in (data.get("review_transcript") or record["transcript"]).splitlines():
            for start in range(0, len(line), 630):
                add("quote", line[start:start+780].strip())
    candidates.sort(key=lambda c: -c[0])
    method = "Local search · Matching records and transcript excerpts"
    if endpoint and candidates:
        short = candidates[:24]
        try:
            similarity = semantic_scores([question[:500]]+[c[2] for c in short], endpoint, "nomic-embed-text")
            candidates = sorted([(s + 6*max(0, float(v)-.55), m, line)
                                 for (s,m,line),v in zip(short, similarity)], key=lambda c:-c[0])
            method = "Semantic search · Ranked with nomic-embed-text"
        except (ImportError, OSError, RuntimeError, ValueError, KeyError, IndexError, TypeError, requests.RequestException):
            candidates = local_rank(question, short)
            method = "Semantic search · local vocabulary and similarity ranking"
    results = {}
    for score, meta, line in candidates:
        if score <= 0:
            break
        if meta["id"] not in results and len(results) >= 4:
            continue
        lines = results.setdefault(meta["id"],dict(meta, evidence=[]))["evidence"]
        if len(lines) < (10 if mid and not terms else 3) and not any(normalize(item) in normalize(line) or normalize(line) in normalize(item) for item in lines):
            lines.append(line)
    return list(results.values()), method


def answer(question, matches):
    """Use the first supported record, retaining qualifiers and exact amounts."""
    if not matches:
        return "No supporting record found. Try a name, a topic or another meeting."
    top = matches[0]["evidence"][0]
    intent = concepts(question)
    if " · Due " in top and " — " in top:
        person, task = top.split(" — ", 1)
        deadline = task.rsplit(" · Due ", 1)[1].split(" · ")[0]
        if "owner" in intent:
            if "task" in intent and "assigned" in normalize(question):
                return "\n".join(line for hit in matches for line in hit["evidence"] if " · Due " in line)
            return "Recorded owner — " + person
        if "deadline" in intent:
            return "Recorded deadline — " + deadline
    if "task" in intent and " · Due " in top:
        return "\n".join(line for hit in matches for line in hit["evidence"] if " · Due " in line)
    if "budget" in intent:
        money = [line for line in matches[0]["evidence"] if re.search(r"[$₹€£]\s*\d", line)]
        if money:
            return "\n".join(money[:2])
    return top
