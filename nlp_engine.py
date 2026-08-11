"""
AI Legal Clause Risk Analyzer
NLP-only rule-based engine.

No ML, deep learning, LLM, RAG, or external legal database is used.
The system performs classical NLP preprocessing and deterministic
linguistic/pattern-based risk analysis.
"""

import re
from collections import Counter
from typing import Dict, List, Tuple

from nltk.stem import SnowballStemmer


stemmer = SnowballStemmer("english")

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "than", "of", "to",
    "in", "on", "for", "with", "by", "from", "at", "as", "is", "are", "be",
    "been", "being", "this", "that", "these", "those", "it", "its", "their",
    "there", "here", "such", "any", "all", "each", "may", "shall", "will",
    "would", "could", "should", "must", "can", "into", "within", "under",
    "over", "upon", "during", "after", "before", "through", "which", "who",
    "whom", "whose", "we", "you", "your", "our", "they", "them"
}

RISK_RULES = {
    "Termination Risk": {
        "weight": 3,
        "patterns": [
            r"\bmay terminate\b",
            r"\bterminate (?:this )?agreement\b",
            r"\btermination without notice\b",
            r"\bterminate at any time\b",
            r"\bimmediate termination\b",
            r"\bwithout cause\b",
            r"\bat will\b",
        ],
        "explanation": "The clause may allow termination with limited notice, weak protection, or unclear cause requirements."
    },
    "Liability Risk": {
        "weight": 4,
        "patterns": [
            r"\bunlimited liability\b",
            r"\bliable for any and all\b",
            r"\bshall be liable\b",
            r"\bhold harmless\b",
            r"\bindemnify\b",
            r"\bindemnification\b",
            r"\bconsequential damages\b",
        ],
        "explanation": "The clause may create broad financial responsibility or indemnification obligations."
    },
    "Payment Risk": {
        "weight": 3,
        "patterns": [
            r"\blate fee\b",
            r"\bpenalty\b",
            r"\binterest\b",
            r"\bnon[- ]payment\b",
            r"\bpayment due immediately\b",
            r"\bpayment in advance\b",
            r"\bautomatic renewal\b",
        ],
        "explanation": "The clause may create financial penalties, advance-payment exposure, or unfavorable payment conditions."
    },
    "Confidentiality Risk": {
        "weight": 2,
        "patterns": [
            r"\bconfidential information\b",
            r"\bnon[- ]disclosure\b",
            r"\bdisclose to any third party\b",
            r"\bconfidentiality\b",
        ],
        "explanation": "The clause imposes confidentiality obligations; risk depends on scope, exceptions, and duration."
    },
    "Data Privacy Risk": {
        "weight": 4,
        "patterns": [
            r"\bpersonal data\b",
            r"\bpersonal information\b",
            r"\bdata processing\b",
            r"\bshare.*data\b",
            r"\btransfer.*data\b",
            r"\bthird[- ]party.*data\b",
            r"\bcollect.*data\b",
        ],
        "explanation": "The clause concerns personal or sensitive data and may require careful review of collection, sharing, or transfer terms."
    },
    "Intellectual Property Risk": {
        "weight": 4,
        "patterns": [
            r"\bassign.*intellectual property\b",
            r"\bassign.*ip rights\b",
            r"\bownership of all\b",
            r"\bwork made for hire\b",
            r"\broyalt(?:y|ies)\b",
            r"\blicense.*perpetual\b",
            r"\bexclusive license\b",
        ],
        "explanation": "The clause may transfer, restrict, or broadly license intellectual-property rights."
    },
    "Non-Compete / Restriction Risk": {
        "weight": 4,
        "patterns": [
            r"\bnon[- ]compete\b",
            r"\bnon[- ]competition\b",
            r"\bnon[- ]solicitation\b",
            r"\bsolicit.*employee\b",
            r"\brestrict.*employment\b",
            r"\bcompet(?:e|ing)\b",
        ],
        "explanation": "The clause may restrict future work, competition, customers, or employee solicitation."
    },
    "Dispute / Jurisdiction Risk": {
        "weight": 3,
        "patterns": [
            r"\bexclusive jurisdiction\b",
            r"\bgoverning law\b",
            r"\barbitration\b",
            r"\bwaive.*right\b",
            r"\bclass action waiver\b",
            r"\bvenue\b",
        ],
        "explanation": "The clause controls dispute resolution, governing law, venue, or procedural rights."
    },
    "Ambiguity Risk": {
        "weight": 2,
        "patterns": [
            r"\breasonable\b",
            r"\bpromptly\b",
            r"\bmaterial\b",
            r"\bsubstantial\b",
            r"\bas determined by\b",
            r"\bsole discretion\b",
            r"\bfrom time to time\b",
            r"\bwithout limitation\b",
        ],
        "explanation": "The clause contains broad or subjective wording that may be open to interpretation."
    },
}

POSITIVE_PATTERNS = [
    r"\bsubject to prior written notice\b",
    r"\bwith mutual written consent\b",
    r"\bwith prior written consent\b",
    r"\blimited to\b",
    r"\bnot to exceed\b",
    r"\bexcept as required by law\b",
    r"\bprovided that\b",
]


def normalize_text(text: str) -> str:
    text = text.replace("\r", "\n")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def split_sentences(text: str) -> List[str]:
    text = normalize_text(text)
    if not text:
        return []
    parts = re.split(r"(?<=[.!?;])\s+(?=[A-Z0-9\"'])", text)
    return [p.strip() for p in parts if p.strip()]


def tokenize(text: str) -> List[str]:
    return re.findall(r"[A-Za-z]+(?:[-'][A-Za-z]+)?|\d+(?:\.\d+)?", text.lower())


def remove_stopwords(tokens: List[str]) -> List[str]:
    return [t for t in tokens if t not in STOPWORDS]


def stem_tokens(tokens: List[str]) -> List[str]:
    return [stemmer.stem(t) for t in tokens]


def extract_entities(text: str) -> Dict[str, List[str]]:
    """Lightweight rule-based entity extraction, not a trained NER model."""
    money = re.findall(r"(?:₹|\$|€|£)\s?\d+(?:[,.]\d+)*(?:\s?(?:million|billion|lakh|crore))?", text, re.I)
    percentages = re.findall(r"\b\d+(?:\.\d+)?\s?%", text)
    durations = re.findall(
        r"\b\d+\s+(?:day|days|week|weeks|month|months|year|years)\b", text, re.I
    )
    dates = re.findall(
        r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}[/-]\d{1,2}[/-]\d{1,2})\b",
        text,
    )
    return {
        "money": money,
        "percentages": percentages,
        "durations": durations,
        "dates": dates,
    }


def keyword_frequency(tokens: List[str]) -> List[Tuple[str, int]]:
    counts = Counter(tokens)
    return counts.most_common(12)


def find_matches(text: str) -> Dict[str, List[str]]:
    matches = {}
    for category, rule in RISK_RULES.items():
        found = []
        for pattern in rule["patterns"]:
            found.extend(re.findall(pattern, text, flags=re.I))
        # preserve order and remove duplicates
        unique = []
        seen = set()
        for item in found:
            item = item if isinstance(item, str) else item[0]
            key = item.lower()
            if key not in seen:
                seen.add(key)
                unique.append(item)
        if unique:
            matches[category] = unique
    return matches


def calculate_risk(matches: Dict[str, List[str]], text: str) -> Dict:
    category_scores = {}
    total = 0

    for category, items in matches.items():
        weight = RISK_RULES[category]["weight"]
        score = min(weight * len(items), weight * 2)
        category_scores[category] = score
        total += score

    positive_count = sum(
        1 for pattern in POSITIVE_PATTERNS if re.search(pattern, text, re.I)
    )
    # Protective wording reduces the deterministic score slightly.
    total = max(0, total - positive_count)

    if total >= 12:
        level = "HIGH"
    elif total >= 6:
        level = "MEDIUM"
    else:
        level = "LOW"

    return {
        "score": total,
        "level": level,
        "category_scores": category_scores,
        "protective_terms_found": positive_count,
    }


def analyze_clause(text: str) -> Dict:
    if not text or not text.strip():
        return {"error": "Please enter a legal clause."}

    normalized = normalize_text(text)
    sentences = split_sentences(normalized)
    tokens = tokenize(normalized)
    filtered = remove_stopwords(tokens)
    stems = stem_tokens(filtered)
    matches = find_matches(normalized)
    risk = calculate_risk(matches, normalized)
    entities = extract_entities(normalized)

    flagged_sentences = []
    for sentence in sentences:
        sentence_matches = find_matches(sentence)
        if sentence_matches:
            flagged_sentences.append({
                "sentence": sentence,
                "categories": list(sentence_matches.keys()),
                "matched_terms": sentence_matches,
            })

    category_details = []
    for category, items in matches.items():
        category_details.append({
            "category": category,
            "score": risk["category_scores"].get(category, 0),
            "matched_terms": items,
            "explanation": RISK_RULES[category]["explanation"],
        })

    return {
        "risk_level": risk["level"],
        "risk_score": risk["score"],
        "normalized_text": normalized,
        "sentences": sentences,
        "token_count": len(tokens),
        "filtered_token_count": len(filtered),
        "stemmed_tokens": stems[:40],
        "top_keywords": keyword_frequency(filtered),
        "entities": entities,
        "categories": category_details,
        "flagged_sentences": flagged_sentences,
        "protective_terms_found": risk["protective_terms_found"],
        "method": "Classical NLP + deterministic linguistic/rule-based analysis",
    }
