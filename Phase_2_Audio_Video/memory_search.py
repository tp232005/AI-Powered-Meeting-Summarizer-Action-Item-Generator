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
    words = record["transcript"].split()
    for i in range(0,len(words),65):
        yield f"Words {i+1}–{min(i+90,len(words))}: " + " ".join(words[i:i+90])
    yield record["title"]+" "+analysis.get("short_summary","")

def semantic_scores(texts, endpoint, model):
    import faiss
    vectors = []
    for i in range(0,len(texts),32):
        batch = texts[i:i+32]
        response = requests.post(endpoint.rstrip("/")+"/api/embed",
            json={"model":model,"input":batch},timeout=90)
        response.raise_for_status()
        result = response.json()["embeddings"]
        if len(result) != len(batch):
            raise ValueError("Incomplete embedding response")
        vectors.extend(result)
    matrix = np.ascontiguousarray(vectors,dtype="float32")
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
