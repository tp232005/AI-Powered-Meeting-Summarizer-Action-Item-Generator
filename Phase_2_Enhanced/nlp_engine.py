"""
Advanced NLP Engine for Meeting Summarization
Uses spaCy + NLTK for multi-level summaries, decision detection,
smart task extraction, topic segmentation, risk detection, and productivity scoring.
"""
import re
import math
from collections import Counter, defaultdict
from datetime import datetime, timedelta

import spacy
import nltk
from nltk.tokenize import sent_tokenize as english_sentences, word_tokenize
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

import config
from task_quality import vague_status_update

# ── Initialize NLP resources ──
for folder, package in (("tokenizers", "punkt_tab"), ("corpora", "stopwords")):
    try:
        nltk.data.find(f"{folder}/{package}")
    except LookupError:
        if not nltk.download(package, quiet=True):
            raise RuntimeError(f"Install NLP data with python -m nltk.downloader {package}")

try:
    _nlp = spacy.load("en_core_web_sm")
except OSError as exc:
    raise RuntimeError(
        "The spaCy English model is missing. Install dependencies from requirements.txt."
    ) from exc

try:
    STOP_WORDS = set(stopwords.words("english"))
except Exception:
    try:
        from spacy.lang.en.stop_words import STOP_WORDS as SPACY_STOP_WORDS
        STOP_WORDS = set(SPACY_STOP_WORDS)
    except Exception:
        STOP_WORDS = set()

# ── Sentiment Lexicons ──
POSITIVE_WORDS = {
    "good", "great", "excellent", "fantastic", "wonderful", "amazing", "awesome",
    "perfect", "outstanding", "brilliant", "happy", "positive", "success",
    "successful", "achieve", "accomplished", "approve", "approved", "agree",
    "agreed", "confirmed", "finalized", "completed", "done", "ready", "excited",
    "confident", "efficient", "effective", "innovative", "valuable", "helpful",
    "clear", "productive", "progress", "opportunity", "growth", "improve",
    "improved", "support", "solution", "resolved", "fixed", "smooth", "strong",
    "benefit", "advantage", "recommend", "promising", "optimistic", "pleased",
}
NEGATIVE_WORDS = {
    "bad", "poor", "terrible", "horrible", "awful", "negative", "failure",
    "failed", "problem", "issue", "concern", "worry", "worried", "delay",
    "delayed", "blocking", "blocked", "stuck", "difficult", "challenge",
    "challenging", "confused", "unclear", "uncertain", "risk", "risky",
    "critical", "urgent", "behind", "missed", "mistake", "error", "bug",
    "broken", "missing", "incomplete", "unfinished", "overdue", "late",
    "slow", "expensive", "conflict", "disagree", "reject", "rejected",
    "denied", "obstacle", "threat", "danger", "shortage", "turnover",
}

TASK_LIST_PREFIX_PATTERN = re.compile(
    r"^(?:[-*]\s*|\d+[.)]\s*|(?:first|second|third|fourth|fifth|sixth|seventh|"
    r"eighth|ninth|tenth|finally|lastly)\b[,:.)]?\s*)",
    re.I,
)
ACTION_SECTION_START_PATTERN = re.compile(
    r"\blet(?:'s)?\s+discuss\s+(?:the\s+)?action items\b",
    re.I,
)
ACTION_SECTION_TITLE_PATTERN = re.compile(
    r"^\s*(?:\d+[.)]\s*)?action items?(?:\s+and responsibilities)?\s*[:.]?\s*$",
    re.I,
)
ACTION_SECTION_END_PATTERN = re.compile(
    r"\blet(?:'s)?\s+discuss\s+(?:the\s+)?(?:overall\s+)?"
    r"(?:timeline|deadlines|next steps)\b",
    re.I,
)


def sent_tokenize(text):
    """Keep Indic sentence boundaries when using the English tokenizer."""
    if "।" not in text:
        return english_sentences(text)
    return [sentence for part in re.split(r"(?<=।)\s*",text)
            if part.strip() for sentence in english_sentences(part)]


def lexical_word(token):
    return token.isalpha() or bool(re.search(r"[\u0904-\u0939]",token))


class MeetingAnalyzer:
    """Full meeting analysis pipeline."""

    def __init__(self):
        self.nlp = _nlp
        self.action_patterns = [re.compile(pattern, re.I) for pattern in config.ACTION_PATTERNS]

    def _starts_with_task_verb(self, text: str) -> bool:
        return any(pattern.match(text) for pattern in self.action_patterns)

    # ═══════════════════════════════════════════
    #  PUBLIC API
    # ═══════════════════════════════════════════

    def analyze(self, transcript: str, summary_len=None) -> dict:
        """Run full analysis pipeline on a meeting transcript."""
        if not transcript or not transcript.strip():
            return {"error": "Please provide a transcript."}

        # Parse speakers
        speakers, utterances = self._parse_speakers(transcript)
        has_speakers = len(speakers) > 0
        body_text = " ".join(u["speech"] for u in utterances) if has_speakers else transcript

        sentences = sent_tokenize(transcript)
        short_summary, detailed_summary = self._summaries(
            sentences, (summary_len or config.SHORT_SUMMARY_SENTENCES, config.DETAILED_SUMMARY_SENTENCES)
        )
        bullet_points = self._extract_bullet_points(transcript, config.BULLET_POINTS_COUNT)
        decisions = self._detect_decisions(transcript)
        tasks = self._extract_tasks(transcript, speakers, None)
        topics = self._segment_topics(transcript)
        keywords = self._extract_keywords(body_text)
        risks = self._detect_risks(transcript)
        participants = self._analyze_participants(speakers, utterances) if has_speakers else []
        sentiment = self._analyze_sentiment(body_text)
        speaker_sentiments = self._speaker_sentiments(speakers) if has_speakers else {}
        readability = self._readability(transcript)
        stats = self._compute_stats(transcript, utterances, sentences)
        productivity_score = self._compute_productivity_score(
            tasks, decisions, participants, sentences, risks, readability
        )

        return {
            "short_summary": short_summary,
            "detailed_summary": detailed_summary,
            "bullet_points": bullet_points,
            "decisions": decisions,
            "tasks": tasks,
            "topics": topics,
            "keywords": keywords,
            "risks": risks,
            "participants": participants,
            "sentiment": sentiment,
            "speaker_sentiments": speaker_sentiments,
            "readability": readability,
            "stats": stats,
            "productivity_score": productivity_score,
            "speakers": speakers,
            "utterances": utterances,
            "has_speakers": has_speakers,
            "timestamp": datetime.now().isoformat(),
        }

    def analyze_hierarchical(self, transcript: str, chunk_chars: int = None, summary_len=None) -> dict:
        """Analyze all transcript chunks, then aggregate their evidence.

        This keeps long meetings complete while ensuring the expensive NLP and
        optional LLM layers receive bounded pieces of text.
        """
        chunk_chars = max(80, chunk_chars or config.TRANSCRIPT_CHUNK_CHARS)
        if len(transcript) <= chunk_chars:
            return self.analyze(transcript, summary_len)

        chunks = []
        start = 0
        while start < len(transcript):
            end = min(start + chunk_chars, len(transcript))
            if end < len(transcript):
                boundary = transcript.rfind("\n", start, end)
                if boundary <= start + chunk_chars // 2:
                    boundary = max(transcript.rfind(mark, start, end) + 1 for mark in (". ", "! ", "? "))
                if boundary <= start + chunk_chars // 2:
                    boundary = transcript.rfind(" ", start, end)
                if boundary > start + chunk_chars // 2:
                    end = boundary
            chunk_text = transcript[start:end].strip()
            if chunk_text:
                if start and not re.match(r"^[A-Z\u0904-\u0939][\w\u0900-\u0963 .'-]{0,32}:",chunk_text):
                    previous = chunks[-1].get("utterances",[]) if chunks else []
                    if previous:
                        chunk_text = previous[-1]["speaker"]+": "+chunk_text
                chunk_result = self.analyze(chunk_text, summary_len)
                if "error" not in chunk_result:
                    chunks.append(chunk_result)
            start = end

        if not chunks:
            return {"error": "Transcript could not be divided into analyzable sections."}

        compact_context = "\n\n".join(
            f"Chunk {index}: {chunk.get('short_summary', '')} "
            f"Key points: {'; '.join(chunk.get('bullet_points', [])[:4])}"
            for index, chunk in enumerate(chunks, start=1)
        )
        global_result = self.analyze(compact_context, summary_len)
        global_result["decisions"] = self._merge_text_items(
            item for chunk in chunks for item in chunk.get("decisions", [])
        )
        global_result["tasks"] = self._merge_tasks(
            task for chunk in chunks for task in chunk.get("tasks", [])
        )
        global_result["risks"] = self._merge_risks(
            risk for chunk in chunks for risk in chunk.get("risks", [])
        )
        global_result["chunk_summaries"] = [
            {"index": index, "summary": chunk.get("short_summary", "")}
            for index, chunk in enumerate(chunks, start=1)
        ]
        global_result["source_chunk_count"] = len(chunks)
        global_result["source_char_count"] = len(transcript)
        self.refresh_metrics(global_result, transcript)
        global_result["topics"] = self._segment_topics(transcript)
        return global_result

    def refresh_metrics(self, result, transcript):
        speakers, turns = self._parse_speakers(transcript)
        sentences = sent_tokenize(transcript)
        body = " ".join(t["speech"] for t in turns) if turns else transcript
        participants = self._analyze_participants(speakers, turns) if speakers else []
        readability = self._readability(transcript)
        result.update(speakers=speakers, utterances=turns, has_speakers=bool(speakers),
                      participants=participants, speaker_sentiments=self._speaker_sentiments(speakers),
                      sentiment=self._analyze_sentiment(body), readability=readability,
                      stats=self._compute_stats(transcript, turns, sentences),
                      keywords=self._extract_keywords(body))
        result["productivity_score"] = self._compute_productivity_score(
            result["tasks"], result["decisions"], participants, sentences, result["risks"], readability)

    def _merge_text_items(self, items) -> list:
        merged = []
        for item in items:
            if item and not any(self._jaccard(item, existing) > 0.65 for existing in merged):
                merged.append(item)
        return merged

    def _merge_tasks(self, tasks) -> list:
        merged = []
        for task in tasks:
            if not task.get("task") or vague_status_update(task["task"]):
                continue
            duplicate = next(
                (existing for existing in merged
                 if self._jaccard(task["task"], existing["task"]) > 0.65
                 and (task.get("assignee") == existing.get("assignee") or "Team" in (task.get("assignee"), existing.get("assignee")))
                 and (task.get("deadline") == existing.get("deadline") or "Not specified" in (task.get("deadline"), existing.get("deadline")))),
                None,
            )
            if duplicate:
                if duplicate.get("deadline") == "Not specified" and task.get("deadline") != "Not specified":
                    duplicate["deadline"] = task["deadline"]
                if duplicate.get("assignee") == "Team" and task.get("assignee") != "Team":
                    duplicate["assignee"] = task["assignee"]
            else:
                merged.append(dict(task))
        return merged

    def _merge_risks(self, risks) -> list:
        merged = []
        for risk in risks:
            description = risk.get("description", "")
            if description and not any(self._jaccard(description, existing.get("description", "")) > 0.65 for existing in merged):
                merged.append(dict(risk))
        return merged

    # ═══════════════════════════════════════════
    #  SPEAKER PARSING
    # ═══════════════════════════════════════════

    def _parse_speakers(self, text: str) -> tuple:
        lines = [l.strip() for l in text.split("\n") if l.strip()]
        speakers = defaultdict(list)
        utterances = []
        patterns = [
            re.compile(r"^([\u0904-\u0939][\u0900-\u0963 .'-]{0,32}):\s*(.+)"),
            re.compile(r"^([A-Z][a-zA-Z0-9_ .'-]{0,32}):\s*(.+)"),
            re.compile(r"^\[([A-Z][a-zA-Z0-9_ .'-]{0,32})\]\s*(.+)"),
            re.compile(r"^([A-Z][a-zA-Z0-9_ .'-]{0,32})\s+[-–—]\s+(.+)"),
        ]
        for line in lines:
            line = re.sub(r"^\[\d\d?:\d\d(?::\d\d)?\]\s*", "", line)
            if re.match(r"^(?:Meeting|Date|Duration|Participants|Language|Deadline|Action items|Title):",line,re.I):
                continue
            matched = False
            for pat in patterns:
                m = pat.match(line)
                if m:
                    spk, speech = m.group(1).strip(), m.group(2).strip()
                    speakers[spk].append(speech)
                    utterances.append({"speaker": spk, "speech": speech})
                    matched = True
                    break
            if not matched and utterances:
                utterances[-1]["speech"] += " " + line
                last_spk = utterances[-1]["speaker"]
                speakers[last_spk][-1] += " " + line
        return dict(speakers), utterances

    # ═══════════════════════════════════════════
    #  MULTI-LEVEL SUMMARIES
    # ═══════════════════════════════════════════

    def _summarize(self, text: str, n: int = 5) -> str:
        return self._summaries(sent_tokenize(text), (n,))[0]

    def _summaries(self, sentences, limits):
        """Share sentence ranking across both summary lengths."""
        if len(sentences) <= min(limits):
            return tuple(" ".join(sentences) for _ in limits)

        # Build TF-IDF matrix
        try:
            vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
            tfidf_matrix = vectorizer.fit_transform(sentences)
        except ValueError:
            return tuple(" ".join(sentences[:n]) for n in limits)

        # Score each sentence
        scores = []
        for i, sent in enumerate(sentences):
            tfidf_score = float(tfidf_matrix[i].sum())
            # Positional weighting
            if i == 0 or i == len(sentences) - 1:
                pos_w = 1.4
            elif i < len(sentences) * 0.2:
                pos_w = 1.2
            else:
                pos_w = 1.0
            # Length penalty
            words = len(sent.split())
            len_w = 0.5 if words < 5 else (0.8 if words > 50 else 1.0)
            scores.append((i, tfidf_score * pos_w * len_w, sent))

        ranked = sorted(scores, key=lambda x: x[1], reverse=True)
        return tuple(
            " ".join(sentences) if len(sentences) <= n else
            " ".join(t[2].strip() for t in sorted(ranked[:n]))
            for n in limits
        )

    def _extract_bullet_points(self, text: str, n: int = 8) -> list:
        """Extract key bullet points from the transcript."""
        sentences = sent_tokenize(text)
        if len(sentences) <= n:
            return [s.strip() for s in sentences]

        importance_patterns = [
            re.compile(r"\b(important|critical|key|main|primary|major|significant|essential)\b", re.I),
            re.compile(r"\b(decided|agreed|approved|confirmed|action|task|deadline)\b", re.I),
            re.compile(r"\b(budget|cost|revenue|timeline|launch|release|milestone)\b", re.I),
            re.compile(r"\b(issue|problem|concern|risk|blocker|challenge)\b", re.I),
            re.compile(r"\b(recommend|propose|suggest|plan|strategy)\b", re.I),
        ]
        scored = []
        for sent in sentences:
            score = sum(2 for p in importance_patterns if p.search(sent))
            words = [w.lower() for w in word_tokenize(sent) if lexical_word(w) and w.lower() not in STOP_WORDS]
            score += len(words) * 0.05
            if len(sent.split()) < 5:
                score *= 0.3
            scored.append((score, sent.strip()))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [s[1] for s in scored[:n] if len(s[1]) > 15]

    # ═══════════════════════════════════════════
    #  DECISION DETECTION
    # ═══════════════════════════════════════════

    def _detect_decisions(self, text: str) -> list:
        """Detect decisions using multiple regex patterns."""
        sentences = sent_tokenize(text)
        patterns = [re.compile(p, re.I) for p in config.DECISION_PATTERNS]
        patterns.append(re.compile(r"ठरवले|ठरले|मंजूर केले|निर्णय घेतला|तय किया|फैसला किया|निर्णय लिया"))
        decisions = []
        seen = set()
        for sent in sentences:
            if any(p.search(sent) for p in patterns):
                clean = sent.strip()
                if clean not in seen and len(clean) > 15:
                    seen.add(clean)
                    decisions.append(clean)
        return decisions

    # ═══════════════════════════════════════════
    #  SMART TASK EXTRACTION
    # ═══════════════════════════════════════════

    def _is_action_item_candidate(self, sentence: str, speaker_names: list) -> bool:
        """Keep explicit assignments, requests, and clearly enumerated tasks."""
        candidate = re.sub(r"^\[\d{1,2}:\d{2}(?::\d{2})?\]\s*", "", sentence.strip())
        for name in sorted(speaker_names, key=len, reverse=True):
            candidate = re.sub(
                rf"^{re.escape(name)}\s*:\s*", "", candidate, flags=re.I
            )

        list_prefix = TASK_LIST_PREFIX_PATTERN.match(candidate)
        if list_prefix:
            candidate = candidate[list_prefix.end():].lstrip()
            candidate = re.sub(
                r"^(?:action item|task)\s*(?::|-)?\s*", "", candidate, flags=re.I
            )
            candidate = re.sub(
                r"^(?:(?:(?:I|we|you)\s+)?"
                r"(?:will|shall|must|should|need to|needs to|plan to|"
                r"am going to|are going to)\s+|(?:I|we|you)['’]ll\s+)",
                "",
                candidate,
                flags=re.I,
            )
            candidate = re.sub(r"^(?:I|we|you)\s+", "", candidate, flags=re.I)
            return self._starts_with_task_verb(candidate)

        commitment_patterns = [
            r"I\s+(?:will|shall|must|need to|needs to|plan to|plans to|am going to)",
            r"I['’](?:ll|m going to)",
        ]
        commitment_patterns.extend(
            rf"{re.escape(name)}\s+(?:will|shall|must|need to|needs to|"
            r"plan to|plans to|is going to)"
            for name in speaker_names
        )
        commitment = re.match(
            rf"^(?:{'|'.join(commitment_patterns)})\s+",
            candidate,
            flags=re.I,
        )
        if commitment:
            return self._starts_with_task_verb(candidate[commitment.end():])

        request = re.match(
            r"^(?:[A-Z][A-Za-z'-]+,\s*)?(?:please|can you|could you)\s+",
            candidate,
            flags=re.I,
        )
        if request:
            return self._starts_with_task_verb(candidate[request.end():])

        return False

    @staticmethod
    def _action_item_section_sentences(text: str) -> list:
        # A new speaker may begin on a new line with no punctuation.
        blocks = re.split(r"\n(?=\s*(?:\[\d\d?:\d\d(?::\d\d)?\]\s*)?[A-Z][\w .'-]{0,32}:\s)",text)
        sentences = [s for block in blocks for s in sent_tokenize(block)]
        numbered_sentences = []
        pending_number = None
        for sentence in sentences:
            if re.fullmatch(r"\s*\d+[.)]\s*", sentence):
                pending_number = sentence.strip()
                continue
            if pending_number:
                sentence = f"{pending_number} {sentence}"
                pending_number = None
            numbered_sentences.append(sentence)
        if pending_number:
            numbered_sentences.append(pending_number)
        sentences = numbered_sentences

        section_start = next(
            (
                index for index, sentence in enumerate(sentences)
                if ACTION_SECTION_START_PATTERN.search(sentence)
                or ACTION_SECTION_TITLE_PATTERN.fullmatch(sentence.strip())
            ),
            None,
        )
        if section_start is not None:
            section_end = next(
                (
                    index for index in range(section_start + 1, len(sentences))
                    if ACTION_SECTION_END_PATTERN.search(sentences[index])
                    or ACTION_SECTION_TITLE_PATTERN.fullmatch(sentences[index].strip())
                ),
                len(sentences),
            )
            sentences = sentences[section_start + 1:section_end]

        combined = []
        for sentence in sentences:
            if re.match(r"^\s*(?:deadline|due date)\s*:", sentence, re.I) and combined:
                combined[-1] = f"{combined[-1]} {sentence.strip()}"
            else:
                combined.append(sentence)
        return combined

    def _extract_tasks(self, text: str, speakers: dict, doc) -> list:
        """Extract tasks with person, description, deadline, and priority."""
        sentences = self._action_item_section_sentences(text)
        speaker_names = list(speakers.keys())

        tasks = []
        speaker = "Team"
        for sent in sentences:
            sent = re.sub(r"^\[\d\d?:\d\d(?::\d\d)?\]\s*", "", sent.strip())
            label = re.match(r"^([^:\n]{1,35}):\s*(.*)$", sent, re.S)
            if label and label[1] in speakers:
                speaker = label[1]
                sent = label[2].strip()
            # Retain the speaker across sentences but give explicit assignments priority.
            named = re.match(r"^([A-Z][\w'-]*(?: [A-Z][\w'-]*)?)\s+(?:will|shall|must|needs to|is responsible for|is going to)\s+(.+)", sent)
            first = re.match(r"^I(?:['’]ll| will| can| shall| need to| am going to| plan to)\s+(.+)",sent,re.I)
            request = re.match(r"^(?:([A-Z][\w'-]*(?: [A-Z][\w'-]*)?),?\s+)?(?i:please|could you(?: please)?|can you(?: please)?)\s+(.+)",sent)
            assignee = "Team"
            if re.search(r"(?:करणार आहे|पाठवेल|पाठवणार आहे|करेगा|करूंगा|करूँगा|करूंगी|करूँगी|भेजेगा|भेजेगी|करू शकते)(?:[।. ]|$)",sent):
                assignee = speaker
                named_indic = re.match(r"^([\u0900-\u0963]+)\s",sent)
                if named_indic and named_indic[1] in speakers:
                    assignee = named_indic[1]
                action = sent
            elif first:
                assignee, action = speaker, first[1]
            elif named and named[1].lower() not in {"we","you","it","this","that","there","the team","they","he","she","everyone"}:
                assignee, action = named[1], named[2]
            elif request:
                assignee, action = request[1] or "Team", request[2]
            elif re.match(r"^(?:you are responsible for|this needs to be completed by)\b", sent,re.I):
                action = sent
            elif self._is_action_item_candidate(sent, speaker_names):
                action = sent
            else:
                continue
            if vague_status_update(sent) or vague_status_update(action):
                continue
            if re.match(r"^(?:not|never|be able to|probably|be there|be late)\b",action,re.I):
                continue
            if first or named or request:
                if not (self._starts_with_task_verb(action) or re.match(
                        r"^(?:ask|bring|email|call|print|arrange|book|meet|provide|run|upload|handle|present|deliver|notify|follow up|send|reach out|organise|work on|finalize|collect|remind|inform|take|make|finish|record|distribute|buy|order|submit|prepare|plan|report|assign|discuss|sign|pay|write|add|remove|change|give|post|investigate|look into|coordinate|request|upload|attend|reserve)\b",action,re.I)
                        or "responsible for" in sent):
                    continue
            if any(t["task"].casefold()==sent.casefold() and t["assignee"]==assignee for t in tasks):
                continue
            deadline = self._extract_deadline(sent, None)

            # Determine priority
            priority = self._determine_priority(sent)

            tasks.append({
                "task": sent.strip(),
                "assignee": assignee,
                "deadline": deadline,
                "priority": priority,
                "status": "pending",
            })

        return tasks

    def _extract_deadline(self, sent: str, doc) -> str:
        """Extract deadline using spaCy NER + regex fallback."""
        from transcript_quality import DATE
        literal = DATE.search(sent)
        if literal:
            return literal.group(0).title()
        day_month_year = re.search(
            r"\b\d{1,2}(?:st|nd|rd|th)?\s+"
            r"(?:january|february|march|april|may|june|july|august|september|"
            r"october|november|december)\s+\d{4}\b",
            sent,
            re.I,
        )
        if day_month_year:
            return day_month_year.group(0).title()

        explicit = re.search(r"\b(?:\d{4}[-/]\d{2}[-/]\d{2}|\d{1,2}[./-]\d{1,2}[./-]\d{2,4}|(?:next |this )?(?:mon|tues|wednes|thurs|fri|satur|sun)day|tomorrow|today|tonight|end of (?:this )?(?:week|day|month))\b", sent,re.I)
        if explicit:
            return explicit[0].title()
        for token, relative in (("उद्या","Tomorrow"),("आज","Today"),("कल तक","Tomorrow")):
            if token in sent:
                return relative
        if doc is None:
            doc = self.nlp(sent)
        for ent in doc.ents:
            if ent.label_ == "DATE":
                return ent.text

        # Regex fallback
        date_patterns = [
            re.compile(r"\b(by\s+)?(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", re.I),
            re.compile(r"\b(by\s+)?(january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2}(?:st|nd|rd|th)?\b", re.I),
            re.compile(r"\b(by\s+)?(end\s+of\s+(?:day|week|month|quarter|year|this\s+week))\b", re.I),
            re.compile(r"\b(by\s+)?(tomorrow|today|tonight|eod|asap|next\s+\w+)\b", re.I),
            re.compile(r"\b(by\s+)?(\d{1,2}/\d{1,2}/\d{2,4})\b"),
            re.compile(r"\b(by\s+)?(Q[1-4]\s*\d{4})\b", re.I),
        ]
        for pat in date_patterns:
            m = pat.search(sent)
            if m:
                result = m.group(0).strip()
                result = re.sub(r"^by\s+", "", result, flags=re.I)
                return result.strip().title()

        return "Not specified"

    def _determine_priority(self, sent: str) -> str:
        """Determine task priority based on keywords."""
        sent_lower = sent.lower()
        if any(kw in sent_lower for kw in config.HIGH_PRIORITY_KEYWORDS):
            return "high"
        if any(kw in sent_lower for kw in config.MEDIUM_PRIORITY_KEYWORDS):
            return "medium"
        return "low"

    # ═══════════════════════════════════════════
    #  TOPIC SEGMENTATION
    # ═══════════════════════════════════════════

    def _segment_topics(self, text: str) -> list:
        """Segment meeting into topics using TF-IDF + cosine similarity."""
        sentences = sent_tokenize(text)
        if len(sentences) < 4:
            return [{"topic": "General Discussion", "sentences": sentences, "keywords": []}]

        # TF-IDF for sentences
        try:
            vectorizer = TfidfVectorizer(stop_words="english", max_features=3000)
            tfidf = vectorizer.fit_transform(sentences)
        except ValueError:
            return [{"topic": "General Discussion", "sentences": sentences, "keywords": []}]

        # TF-IDF rows have unit L2 norm. Compute adjacent dot products in one pass.
        similarities = np.asarray(tfidf[:-1].multiply(tfidf[1:]).sum(axis=1)).ravel().tolist()

        # Find topic boundaries (low similarity = topic change)
        threshold = np.mean(similarities) - 0.5 * np.std(similarities) if similarities else 0.1
        min_segment = max(2, len(sentences) // 10)

        segments = []
        current = [sentences[0]]
        for i, sim in enumerate(similarities):
            if sim < threshold and len(current) >= min_segment:
                segments.append(current)
                current = [sentences[i + 1]]
            else:
                current.append(sentences[i + 1])
        if current:
            segments.append(current)

        # Label each segment
        topics = []
        for seg in segments[:config.MAX_TOPICS]:
            seg_text = " ".join(seg)
            kws = self._extract_keywords(seg_text, top=3)
            topic_name = " / ".join(k["word"].title() for k in kws) if kws else "Discussion"
            topics.append({
                "topic": topic_name,
                "sentences": seg,
                "keywords": [k["word"] for k in kws],
            })
        return topics

    # ═══════════════════════════════════════════
    #  KEYWORD EXTRACTION
    # ═══════════════════════════════════════════

    def _extract_keywords(self, text: str, top: int = 20) -> list:
        """Extract keywords using TF-IDF scoring."""
        words = [w.lower() for w in word_tokenize(text) if lexical_word(w) and len(w) > 3 and w.lower() not in STOP_WORDS]
        freq = Counter(words)
        return [{"word": w, "count": c} for w, c in freq.most_common(top)]

    # ═══════════════════════════════════════════
    #  RISK DETECTION
    # ═══════════════════════════════════════════

    def _detect_risks(self, text: str) -> list:
        """Detect risks mentioned in the meeting."""
        sentences = sent_tokenize(text)
        risk_patterns = [
            re.compile(r"\b(risk|risky|at risk)\b", re.I),
            re.compile(r"\b(concern|worried|worry|fear)\b", re.I),
            re.compile(r"\b(delay|delayed|slipping|behind\s+schedule)\b", re.I),
            re.compile(r"\b(blocking|blocked|blocker|obstacle|bottleneck)\b", re.I),
            re.compile(r"\b(budget\s+overrun|over\s+budget|cost\s+increase)\b", re.I),
            re.compile(r"\b(missing|missed|miss)\s+\w+\s*(deadline|window|date|target)\b", re.I),
            re.compile(r"\b(worst\s+case|if\s+(?:we|this)\s+(?:don'?t|fail|can'?t))\b", re.I),
            re.compile(r"\b(security|vulnerability|compliance|legal)\s+\w*\s*(issue|concern|risk|problem)?\b", re.I),
        ]
        risks = []
        seen = set()
        for sent in sentences:
            match_count = sum(1 for p in risk_patterns if p.search(sent))
            if match_count > 0:
                clean = sent.strip()
                if clean not in seen and len(clean) > 15:
                    severity = "high" if match_count >= 2 else ("medium" if match_count == 1 and any(
                        kw in clean.lower() for kw in ["critical", "blocker", "urgent", "worst case"]
                    ) else "low")
                    seen.add(clean)
                    risks.append({
                        "description": clean,
                        "severity": severity,
                        "keywords": [kw for kw in config.RISK_KEYWORDS if kw in clean.lower()],
                    })
        return risks

    # ═══════════════════════════════════════════
    #  PARTICIPANT CONTRIBUTION ANALYSIS
    # ═══════════════════════════════════════════

    def _analyze_participants(self, speakers: dict, utterances: list) -> list:
        """Analyze each participant's contribution."""
        total_words = sum(len(speech.split()) for speeches in speakers.values() for speech in speeches)
        total_utterances = len(utterances)

        participants = []
        for name, speeches in speakers.items():
            word_count = sum(len(s.split()) for s in speeches)
            utterance_count = len(speeches)
            full_text = " ".join(speeches)

            # Sentiment per speaker
            sentiment = self._analyze_sentiment(full_text)

            # Topics contributed to
            topic_keywords = self._extract_keywords(full_text, top=5)

            participants.append({
                "name": name,
                "utterance_count": utterance_count,
                "word_count": word_count,
                "contribution_pct": round((word_count / max(total_words, 1)) * 100, 1),
                "avg_utterance_length": round(word_count / max(utterance_count, 1), 1),
                "sentiment": sentiment,
                "top_keywords": [k["word"] for k in topic_keywords],
            })

        participants.sort(key=lambda p: p["word_count"], reverse=True)
        return participants

    # ═══════════════════════════════════════════
    #  SENTIMENT ANALYSIS
    # ═══════════════════════════════════════════

    def _analyze_sentiment(self, text: str) -> dict:
        """Lexicon-based sentiment analysis."""
        words = [w.lower() for w in word_tokenize(text) if lexical_word(w)]
        pos = sum(1 for w in words if w in POSITIVE_WORDS)
        neg = sum(1 for w in words if w in NEGATIVE_WORDS)
        total = max(len(words), 1)
        score = (pos - neg) / total
        if score > 0.02:
            label = "positive"
        elif score < -0.02:
            label = "negative"
        else:
            label = "neutral"
        return {"positive": pos, "negative": neg, "score": round(score, 4), "label": label, "total": total}

    def _speaker_sentiments(self, speakers: dict) -> dict:
        """Sentiment per speaker."""
        result = {}
        for name, speeches in speakers.items():
            full = " ".join(speeches)
            s = self._analyze_sentiment(full)
            s["count"] = len(speeches)
            result[name] = s
        return result

    # ═══════════════════════════════════════════
    #  READABILITY
    # ═══════════════════════════════════════════

    def _readability(self, text: str) -> dict:
        """Flesch-Kincaid readability score."""
        words = [w for w in word_tokenize(text) if lexical_word(w)]
        sentences = sent_tokenize(text)
        syllable_count = sum(self._count_syllables(w) for w in words)
        word_count = max(len(words), 1)
        sent_count = max(len(sentences), 1)

        fk = 206.835 - (1.015 * word_count / sent_count) - (84.6 * syllable_count / word_count)
        score = max(0, min(100, round(fk)))
        if score > 70:
            label = "Easy"
        elif score > 50:
            label = "Moderate"
        else:
            label = "Complex"
        return {"score": score, "label": label}

    def _count_syllables(self, word: str) -> int:
        word = word.lower()
        word = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", word)
        word = re.sub(r"^y", "", word)
        matches = re.findall(r"[aeiouy]{1,2}", word)
        return max(1, len(matches))

    # ═══════════════════════════════════════════
    #  STATS
    # ═══════════════════════════════════════════

    def _compute_stats(self, text: str, utterances: list, sentences: list) -> dict:
        words = [w for w in word_tokenize(text) if lexical_word(w)]
        speakers_set = set(u["speaker"] for u in utterances) if utterances else set()
        return {
            "word_count": len(words),
            "sentence_count": len(sentences),
            "speaker_count": len(speakers_set),
            "utterance_count": len(utterances),
            "estimated_duration": round(len(words) / 130),
            "avg_sentence_length": round(len(words) / max(len(sentences), 1), 1),
        }

    # ═══════════════════════════════════════════
    #  PRODUCTIVITY SCORE
    # ═══════════════════════════════════════════

    def _compute_productivity_score(self, tasks, decisions, participants, sentences, risks, readability) -> dict:
        """Composite meeting productivity score (0-100)."""
        sent_count = max(len(sentences), 1)

        # Action density (0-25): more tasks per sentence = more productive
        action_density = min(len(tasks) / sent_count * 50, 1.0) * 25

        # Decision ratio (0-25): decisions made relative to discussion
        decision_ratio = min(len(decisions) / sent_count * 30, 1.0) * 25

        # Participation balance (0-25): how evenly distributed
        if participants:
            contributions = [p["contribution_pct"] for p in participants]
            max_contrib = max(contributions) if contributions else 100
            balance = 1.0 - (max_contrib - 100 / max(len(participants), 1)) / 100
            participation_score = max(0, min(1, balance)) * 25
        else:
            participation_score = 12.5  # neutral

        # Risk awareness (0-15): identifying risks is productive
        risk_score = min(len(risks) / 3, 1.0) * 15

        # Clarity (0-10): based on readability
        clarity_score = (readability["score"] / 100) * 10

        total = round(action_density + decision_ratio + participation_score + risk_score + clarity_score)
        total = max(0, min(100, total))

        if total >= 75:
            grade = "A"
            label = "Excellent"
        elif total >= 60:
            grade = "B"
            label = "Good"
        elif total >= 45:
            grade = "C"
            label = "Average"
        elif total >= 30:
            grade = "D"
            label = "Below Average"
        else:
            grade = "F"
            label = "Needs Improvement"

        return {
            "total": total,
            "grade": grade,
            "label": label,
            "breakdown": {
                "action_density": round(action_density, 1),
                "decision_ratio": round(decision_ratio, 1),
                "participation_balance": round(participation_score, 1),
                "risk_awareness": round(risk_score, 1),
                "clarity": round(clarity_score, 1),
            },
        }

    # ═══════════════════════════════════════════
    #  UTILITY
    # ═══════════════════════════════════════════

    @staticmethod
    def _jaccard(a: str, b: str) -> float:
        sa = set(a.lower().split())
        sb = set(b.lower().split())
        inter = sa & sb
        uni = sa | sb
        return len(inter) / max(len(uni), 1)
