import re
from typing import Dict, Optional, Set


DIR_CANONICAL = [
    "overhead",
    "northeast", "northwest", "southeast", "southwest",
    "north", "south", "east", "west",
]

MOTION_CANONICAL = ["unknown", "approaching", "receding", "steady"]

CLUTTER_LEVELS = ["no clutter", "low clutter", "moderate clutter", "heavy clutter"]


DIR_SYNONYMS = {
    "north": ["north", "to the north", "northern"],
    "south": ["south", "to the south", "southern"],
    "east": ["east", "to the east", "eastern"],
    "west": ["west", "to the west", "western"],
    "northeast": ["northeast", "north east", "north-east", "to the northeast", "to the north east"],
    "northwest": ["northwest", "north west", "north-west", "to the northwest", "to the north west"],
    "southeast": ["southeast", "south east", "south-east", "to the southeast", "to the south east"],
    "southwest": ["southwest", "south west", "south-west", "to the southwest", "to the south west"],
    "overhead": ["overhead", "above", "directly above"],
}

MOTION_SYNONYMS = {
    "approaching": ["approaching", "moving closer", "coming closer", "closing in", "getting closer"],
    "receding": ["receding", "moving away", "going away", "retreating", "farther away"],
    "steady": ["steady", "stationary", "static", "not moving", "stable"],
    "unknown": ["unknown", "uncertain", "unclear"],
}

COUNT_WORDS = {
    "zero": 0,
    "no": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
}

DIR_TO_ID = {k: i for i, k in enumerate(DIR_CANONICAL)}
MOT_TO_ID = {k: i for i, k in enumerate(MOTION_CANONICAL)}
CLUTTER_TO_ID = {k: i for i, k in enumerate(CLUTTER_LEVELS)}


def normalize_text(text: str) -> str:
    text = (text or "").strip().lower()
    text = re.sub(r"(\d)\s*\.\s*(\d)", r"\1.\2", text)
    text = text.replace(";", ". ")
    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text)
    return text


def parse_target_count(text: str) -> int:
    text = normalize_text(text)

    if "no detectable targets" in text or "no targets" in text:
        return 0

    patterns = [
        r"detected\s+targets\s*:\s*(\d+)",
        r"there\s+are\s+(\d+)\s+detected\s+targets",
        r"(\d+)\s+detected\s+targets",
        r"(\d+)\s+targets?\s+detected",
        r"contains\s+(\d+)\s+targets?",
        r"(?:this\s+)?scene\s+contains\s+(\d+)\s+targets?",
        r"there\s+(?:is|are)\s+(\d+)\s+targets?",
        r"(\d+)\s+targets?\s+appear",
        r"there\s+(?:is|are)\s+(\d+)\s+detected",
        r"there\s+(?:is|are)\s+(\d+)\s+target\b",
        r"\b(\d+)\s+targets?\b",
    ]
    for pat in patterns:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            return int(m.group(1))

    for w, v in COUNT_WORDS.items():
        if re.search(rf"\b{w}\s+targets?\b", text):
            return v

    return -1


def canonicalize_direction(text: str) -> Optional[str]:
    t = normalize_text(text)
    for canon, syns in DIR_SYNONYMS.items():
        for s in syns:
            if re.search(rf"\b{re.escape(s)}\b", t):
                return canon
    return None


def canonicalize_motion(text: str) -> Optional[str]:
    t = normalize_text(text)
    for canon, syns in MOTION_SYNONYMS.items():
        for s in syns:
            if re.search(rf"\b{re.escape(s)}\b", t):
                return canon
    return None


def extract_all_directions(text: str) -> Set[str]:
    t = normalize_text(text)
    found = set()
    for canon, syns in DIR_SYNONYMS.items():
        for s in syns:
            if re.search(rf"\b{re.escape(s)}\b", t):
                found.add(canon)
                break
    return found


def extract_all_motions(text: str) -> Set[str]:
    t = normalize_text(text)
    found = set()
    for canon, syns in MOTION_SYNONYMS.items():
        for s in syns:
            if re.search(rf"\b{re.escape(s)}\b", t):
                found.add(canon)
                break
    return found


def parse_summary_info(text: str) -> Dict[str, object]:
    text = normalize_text(text)
    out = {
        "clutter": None,
        "count": None,
        "has_moving": None,
        "directions": set(),
        "motions": set(),
    }

    for c in CLUTTER_LEVELS:
        if c in text:
            out["clutter"] = c
            break

    cnt = parse_target_count(text)
    if cnt != -1:
        out["count"] = cnt

    motions = extract_all_motions(text)
    directions = extract_all_directions(text)
    out["motions"] = motions
    out["directions"] = directions

    if any(m in motions for m in ["approaching", "receding"]):
        out["has_moving"] = True
    elif motions and motions.issubset({"steady", "unknown"}):
        out["has_moving"] = False

    return out