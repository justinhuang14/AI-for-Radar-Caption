import json
import re
from pathlib import Path
from typing import Dict, Tuple, List, Optional, Set

import torch
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm
from transformers import BlipProcessor, BlipForConditionalGeneration


# =========================
# Config
# =========================
CKPT_DIR = "outputs/blip-radar-caption/final"

DATASET_ROOT = Path("dataset_out")
VAL_JSONL = DATASET_ROOT / "jsonl" / "val.jsonl"
OUT_DIR = Path("outputs/blip-radar-caption/eval_semantic")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MAX_NEW_TOKENS = 120
NUM_BEAMS = 7
# Reduce repeated phrases ("the clutter. the clutter.") in beam search.
GENERATE_NO_REPEAT_NGRAM = 3
GENERATE_LENGTH_PENALTY = 1.05
# Bag-level distance match for relaxed metrics (ignores which target owns which number).
RELAXED_DIST_TOL = 15.0


# =========================
# Canonical vocab
# =========================
DIR_CANONICAL = [
    "overhead",
    "northeast", "northwest", "southeast", "southwest",
    "north", "south", "east", "west"
]

MOTION_CANONICAL = ["unknown", "approaching", "receding", "steady"]


DIR_SYNONYMS = {
    "north": [
        "north", "to the north", "northern"
    ],
    "south": [
        "south", "to the south", "southern"
    ],
    "east": [
        "east", "to the east", "eastern"
    ],
    "west": [
        "west", "to the west", "western"
    ],
    "northeast": [
        "northeast", "north east", "north-east", "to the northeast", "to the north east"
    ],
    "northwest": [
        "northwest", "north west", "north-west", "to the northwest", "to the north west"
    ],
    "southeast": [
        "southeast", "south east", "south-east", "to the southeast", "to the south east"
    ],
    "southwest": [
        "southwest", "south west", "south-west", "to the southwest", "to the south west"
    ],
    "overhead": [
        "overhead", "above", "directly above"
    ],
}

MOTION_SYNONYMS = {
    "approaching": [
        "approaching", "moving closer", "coming closer", "closing in", "getting closer"
    ],
    "receding": [
        "receding", "moving away", "going away", "retreating", "farther away"
    ],
    "steady": [
        "steady", "stationary", "static", "not moving", "stable"
    ],
    "unknown": [
        "unknown", "uncertain", "unclear"
    ],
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

CLUTTER_LEVELS = ["no clutter", "low clutter", "moderate clutter", "heavy clutter"]


# =========================
# Path helpers
# =========================
def resolve_image_path(img_str: str, dataset_root: Path) -> str:

    try:
        if not isinstance(img_str, str):
            return ""

        img_str = img_str.strip().replace("\x00", "")
        if len(img_str) == 0:
            return ""

        p = Path(img_str)

        if p.is_absolute():
            return str(p)

        cand1 = Path.cwd() / p
        if cand1.exists():
            return str(cand1)

        cand2 = dataset_root / p
        if cand2.exists():
            return str(cand2)

        return str(cand2)

    except Exception as e:
        print(f"⚠️ resolve_image_path failed for {repr(img_str)}: {e}")
        return str(img_str)


# =========================
# Text normalization
# =========================
def normalize_text(text: str) -> str:
    text = text.strip().lower()

    # fix decimal spacing
    text = re.sub(r"(\d)\s*\.\s*(\d)", r"\1.\2", text)

    # normalize separators
    text = text.replace(";", ". ")
    text = text.replace("\n", " ")

    # collapse spaces
    text = re.sub(r"\s+", " ", text)
    return text


def normalize_summary_text(text: str) -> str:
    text = normalize_text(text)
    text = re.sub(r"[^\w\s\.]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def token_set(text: str) -> Set[str]:
    text = normalize_summary_text(text)
    toks = re.findall(r"\b[a-z0-9]+\b", text)
    stop = {
        "this", "that", "the", "a", "an", "is", "are", "was", "were", "of", "and",
        "include", "includes", "including", "contains", "contain", "observed",
        "states", "state", "scenario", "frame", "caption", "target", "targets", "point"
    }
    return {t for t in toks if t not in stop}


def jaccard_similarity(a: str, b: str) -> float:
    sa = token_set(a)
    sb = token_set(b)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


# =========================
# Canonical mapping helpers
# =========================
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


def f1_from_sets(gt_set: Set[str], pr_set: Set[str]) -> Tuple[float, float, float]:
    if not gt_set and not pr_set:
        return 1.0, 1.0, 1.0
    if not gt_set:
        return 0.0, 1.0, 0.0
    if not pr_set:
        return 1.0, 0.0, 0.0

    tp = len(gt_set & pr_set)
    prec = tp / max(len(pr_set), 1)
    rec = tp / max(len(gt_set), 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return prec, rec, f1


# =========================
# Split full text into summary/detail
# =========================
def split_text_fields(item: dict) -> Tuple[str, str]:
    """
    Supports:
      1) summary in item["scenario_summary"]
      2) summary in item["meta"]["scenario_summary"]
      3) combined text format
      4) fallback: item["text"] is detail only
    """
    summary_text = item.get("scenario_summary", "")
    detail_text = item.get("detailed_caption", "")

    meta = item.get("meta", {})
    if not summary_text and isinstance(meta, dict):
        summary_text = meta.get("scenario_summary", "")

    if not detail_text:
        detail_text = item.get("text", "")

    if summary_text or detail_text:
        return summary_text.strip(), detail_text.strip()

    text = item.get("text", "").strip()

    # more tolerant splitting
    m = re.search(
        r"(?:scenario\s*summary|summary)\s*:\s*(.*?)\s*(?:(?:detailed|frame)\s*caption|target\s*details?)\s*:\s*(.*)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if m:
        return m.group(1).strip(), m.group(2).strip()

    return "", text


def split_pred_text(text: str) -> Tuple[str, str]:
    text = text.strip()

    m = re.search(
        r"(?:scenario\s*summary|summary)\s*:\s*(.*?)\s*(?:(?:detailed|frame)\s*caption|target\s*details?)\s*:\s*(.*)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if m:
        return m.group(1).strip(), m.group(2).strip()

    # Model often paraphrases without "Frame caption:"; split before first per-target / count line.
    detail_starts = [
        r"\btarget\s+t?\d+\b",
        r"detected\s+targets\s*:\s*\d",
        r"\d+\s+targets\s+detected\.?",
        r"there\s+are\s+\d+\s+detected\s+targets",
    ]
    for pat in detail_starts:
        m2 = re.search(pat, text, flags=re.IGNORECASE)
        if not m2:
            continue
        if m2.start() > 0:
            return text[: m2.start()].strip(), text[m2.start() :].strip()
        return "", text.strip()

    # Global scenario text only (no target lines): credit summary metrics, not detail.
    if re.search(r"clutter|scenario|targets\s+appear", text, flags=re.IGNORECASE) and not re.search(
        r"\btarget\s+t?\d+\b", text, flags=re.IGNORECASE
    ):
        return text, ""

    return "", text


# =========================
# Count parsing
# =========================
def parse_target_count(text: str) -> int:
    text = normalize_text(text)

    if "no detectable targets" in text or "no targets" in text:
        return 0

    # More specific first (avoid picking stray digits).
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


def parse_target_count_max_target_index(text: str) -> int:
    """Infer count from highest Target k index if verbal count is missing."""
    if not text or not text.strip():
        return -1
    t = normalize_text(text)
    ids = re.findall(r"\btarget\s*t?(\d+)\b", t, flags=re.IGNORECASE)
    if not ids:
        return -1
    return max(int(x) for x in ids)


def parse_predicted_target_count(pred_detail: str, pred_summary: str, pred_full: str) -> int:
    """
    Align with GT: `gt_count` uses verbal `parse_target_count(gt_detail)` only.

    Use the same verbal count on the prediction side: detail first (frame caption), then
    summary, then full. If no digit/phrase is found, fall back to max Target k index (T1..Tk).

    We do not cap verbal count by mxt: the model often states the correct total (e.g. "3
    detected targets") but botches labels ("target a", "target c3"); capping to mxt=1 then
    punishes a metric that is meant to match the opening count line, not enumerate T-slots.
    """
    for part in (pred_detail, pred_summary, pred_full):
        if not part or not part.strip():
            continue
        c = parse_target_count(part)
        if c >= 0:
            return c
    combined = " ".join(p for p in (pred_detail, pred_summary, pred_full) if p)
    mxt = parse_target_count_max_target_index(combined)
    return mxt if mxt >= 0 else -1


# =========================
# Flexible target parsing
# =========================
def split_candidate_target_spans(text: str) -> List[str]:
    """
    Split text into likely target-level chunks.
    Much more tolerant than one strict regex.
    """
    text = normalize_text(text)

    chunks = []

    # split by explicit target markers if present
    parts = re.split(r"(?=\btarget\s*t?\d+\b)", text, flags=re.IGNORECASE)
    for p in parts:
        p = p.strip(" .")
        if p:
            chunks.append(p)

    # fallback: sentence split
    if len(chunks) <= 1:
        chunks = [s.strip(" .") for s in re.split(r"[\.]+", text) if s.strip()]

    # keep only chunks mentioning target or direction-like statements
    filtered = []
    for c in chunks:
        if "target" in c or extract_all_directions(c) or re.search(r"\b\d+(?:\.\d+)?\s*(?:meters|meter|m)\b", c):
            filtered.append(c)

    return filtered


def parse_target_id(span: str, idx: int) -> str:
    m = re.search(r"\btarget\s*(t?\d+)\b", span, flags=re.IGNORECASE)
    if m:
        tid = m.group(1).upper()
        if not tid.startswith("T"):
            tid = "T" + tid
        return tid
    return f"T{idx+1}"


def parse_distance(span: str) -> Optional[float]:
    span = normalize_text(span)

    patterns = [
        r"at\s+([0-9]+(?:\.[0-9]+)?)\s*(?:meters|meter|m)\b",
        r"([0-9]+(?:\.[0-9]+)?)\s*(?:meters|meter|m)\b",
        r"distance\s+(?:is\s+)?([0-9]+(?:\.[0-9]+)?)",
    ]
    for pat in patterns:
        m = re.search(pat, span, flags=re.IGNORECASE)
        if m:
            return float(m.group(1))
    return None


def parse_direction(span: str) -> Optional[str]:
    return canonicalize_direction(span)


def parse_motion(span: str) -> Optional[str]:
    return canonicalize_motion(span)


def parse_targets_info(text: str) -> Dict[str, Dict[str, object]]:
    """
    Flexible target parser:
    accepts many sentence variants instead of one exact template.
    """
    spans = split_candidate_target_spans(text)
    out = {}

    for i, span in enumerate(spans):
        direction = parse_direction(span)
        distance_m = parse_distance(span)
        motion = parse_motion(span)

        # only keep spans that contain at least one useful target attribute
        if direction is None and distance_m is None and motion is None:
            continue

        tid = parse_target_id(span, i)
        out[tid] = {
            "direction": direction if direction is not None else "unknown_dir",
            "distance_m": distance_m if distance_m is not None else -1.0,
            "motion": motion if motion is not None else "unknown",
            "raw_span": span,
        }

    return out


def extract_all_distances_m(text: str) -> List[float]:
    """All distance literals in text (meters / m), for bag-level relaxed scoring."""
    t = normalize_text(text)
    return [
        float(m.group(1))
        for m in re.finditer(r"\b([0-9]+(?:\.[0-9]+)?)\s*(?:meters|meter|m)\b", t)
    ]


def relaxed_dir_presence_recall(
    gt_targets: Dict[str, Dict[str, object]], pr_dirs: Set[str]
) -> float:
    """Fraction of GT targets whose canonical direction appears anywhere in prediction."""
    if not gt_targets:
        return 0.0
    hits = 0
    for g in gt_targets.values():
        d = g["direction"]
        if d == "unknown_dir" or d in pr_dirs:
            hits += 1
    return hits / len(gt_targets)


def relaxed_mot_presence_recall(
    gt_targets: Dict[str, Dict[str, object]], pr_mots: Set[str]
) -> float:
    if not gt_targets:
        return 0.0
    hits = 0
    for g in gt_targets.values():
        m = g["motion"]
        if m == "unknown" or m in pr_mots:
            hits += 1
    return hits / len(gt_targets)


def relaxed_dist_presence_recall(
    gt_targets: Dict[str, Dict[str, object]], pr_dists: List[float], tol: float
) -> float:
    """Each GT target: some predicted distance within tol of GT distance."""
    if not gt_targets:
        return 0.0
    hits = 0
    for g in gt_targets.values():
        gd = float(g["distance_m"])
        if gd < 0:
            hits += 1
            continue
        if pr_dists and any(abs(gd - p) <= tol for p in pr_dists):
            hits += 1
    return hits / len(gt_targets)


def relaxed_triplet_presence_recall(
    gt_targets: Dict[str, Dict[str, object]],
    pr_dirs: Set[str],
    pr_mots: Set[str],
    pr_dists: List[float],
    tol: float,
) -> float:
    """GT slot ignored: count target if dir+mot appear globally AND a distance matches."""
    if not gt_targets:
        return 0.0
    hits = 0
    for g in gt_targets.values():
        d_ok = g["direction"] == "unknown_dir" or g["direction"] in pr_dirs
        m_ok = g["motion"] == "unknown" or g["motion"] in pr_mots
        gd = float(g["distance_m"])
        dist_ok = gd < 0 or (bool(pr_dists) and any(abs(gd - p) <= tol for p in pr_dists))
        if d_ok and m_ok and dist_ok:
            hits += 1
    return hits / len(gt_targets)


# =========================
# Summary parsing
# =========================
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

    # relaxed moving flag
    if any(m in motions for m in ["approaching", "receding"]):
        out["has_moving"] = True
    elif motions and motions.issubset({"steady", "unknown"}):
        out["has_moving"] = False

    return out


# =========================
# Generation
# =========================
@torch.no_grad()
def generate_caption(model, processor, image_path: str) -> str:
    image = Image.open(image_path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt")
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    out = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        num_beams=NUM_BEAMS,
        length_penalty=GENERATE_LENGTH_PENALTY,
        no_repeat_ngram_size=GENERATE_NO_REPEAT_NGRAM,
    )
    return processor.decode(out[0], skip_special_tokens=True)


# =========================
# Main
# =========================
def main(max_eval: Optional[int] = None):
    processor = BlipProcessor.from_pretrained(CKPT_DIR)
    model = BlipForConditionalGeneration.from_pretrained(CKPT_DIR).to(DEVICE)
    model.eval()

    with open(VAL_JSONL, "r", encoding="utf-8") as f:
        lines = f.readlines()

    if max_eval is not None:
        lines = lines[:max_eval]

    total_used = 0
    bad_images = 0

    # detail: count accuracy + relaxed bag metrics
    count_correct = 0
    count_total = 0

    # relaxed detail metrics (no Target-ID alignment)
    relaxed_detail_jaccard_list: List[float] = []
    relaxed_detail_dir_f1_list: List[float] = []
    relaxed_detail_mot_f1_list: List[float] = []
    relaxed_dir_presence_list: List[float] = []
    relaxed_mot_presence_list: List[float] = []
    relaxed_dist_presence_list: List[float] = []
    relaxed_triplet_presence_list: List[float] = []

    # summary metrics
    summary_exact_list = []
    summary_jaccard_list = []

    summary_clutter_correct = 0
    summary_clutter_total = 0

    summary_count_correct = 0
    summary_count_total = 0

    summary_motion_correct = 0
    summary_motion_total = 0

    summary_dir_prec_list = []
    summary_dir_rec_list = []
    summary_dir_f1_list = []

    summary_mot_prec_list = []
    summary_mot_rec_list = []
    summary_mot_f1_list = []

    pred_jsonl_path = OUT_DIR / "predictions.jsonl"
    if pred_jsonl_path.exists():
        pred_jsonl_path.unlink()

    for line in tqdm(lines, desc="Evaluating"):
        item = json.loads(line)
        img_str = item["image"]
        try:
            img_path = resolve_image_path(img_str, DATASET_ROOT)
        except Exception as e:
            print(f"⚠️ path resolve crashed for {repr(img_str)}: {e}")
            bad_images += 1
            continue

        gt_summary_text, gt_detail_text = split_text_fields(item)
        full_gt_text = item.get("text", "")

        try:
            pred_text = generate_caption(model, processor, img_path)
        except (FileNotFoundError, UnidentifiedImageError, OSError, ValueError, SyntaxError):
            bad_images += 1
            continue

        pred_summary_text, pred_detail_text = split_pred_text(pred_text)
        total_used += 1

        # -------------------------
        # Detail: count accuracy + relaxed metrics
        # -------------------------
        gt_count = parse_target_count(gt_detail_text)
        pr_count = parse_predicted_target_count(pred_detail_text, pred_summary_text, pred_text)
        if gt_count != -1:
            count_total += 1
            if pr_count == gt_count:
                count_correct += 1

        gt_targets = parse_targets_info(gt_detail_text)
        pr_targets = parse_targets_info(pred_detail_text)

        # -------------------------
        # Relaxed detail metrics (lexical + bag-of-attributes; ignores T1/T2 slotting)
        # -------------------------
        if gt_detail_text.strip():
            relaxed_detail_jaccard_list.append(
                jaccard_similarity(gt_detail_text, pred_detail_text)
            )
            gtd_dirs = extract_all_directions(gt_detail_text)
            prd_dirs = extract_all_directions(pred_detail_text)
            _, _, ddf1 = f1_from_sets(gtd_dirs, prd_dirs)
            relaxed_detail_dir_f1_list.append(ddf1)

            gtd_mots = extract_all_motions(gt_detail_text)
            prd_mots = extract_all_motions(pred_detail_text)
            _, _, mdf1 = f1_from_sets(gtd_mots, prd_mots)
            relaxed_detail_mot_f1_list.append(mdf1)

        if gt_targets:
            scope = normalize_text(
                f"{pred_detail_text or ''} {pred_summary_text or ''}"
            )
            pr_bag_dirs = extract_all_directions(scope)
            pr_bag_mots = extract_all_motions(scope)
            pr_bag_dists = extract_all_distances_m(scope)

            relaxed_dir_presence_list.append(
                relaxed_dir_presence_recall(gt_targets, pr_bag_dirs)
            )
            relaxed_mot_presence_list.append(
                relaxed_mot_presence_recall(gt_targets, pr_bag_mots)
            )
            relaxed_dist_presence_list.append(
                relaxed_dist_presence_recall(
                    gt_targets, pr_bag_dists, RELAXED_DIST_TOL
                )
            )
            relaxed_triplet_presence_list.append(
                relaxed_triplet_presence_recall(
                    gt_targets,
                    pr_bag_dirs,
                    pr_bag_mots,
                    pr_bag_dists,
                    RELAXED_DIST_TOL,
                )
            )

        # -------------------------
        # Summary metrics
        # -------------------------
        if gt_summary_text.strip():
            gt_sum_norm = normalize_summary_text(gt_summary_text)
            pr_sum_norm = normalize_summary_text(pred_summary_text)

            summary_exact_list.append(int(gt_sum_norm == pr_sum_norm and gt_sum_norm != ""))
            summary_jaccard_list.append(jaccard_similarity(gt_summary_text, pred_summary_text))

            gt_summary_info = parse_summary_info(gt_summary_text)
            pr_summary_info = parse_summary_info(pred_summary_text)

            if gt_summary_info["clutter"] is not None:
                summary_clutter_total += 1
                if gt_summary_info["clutter"] == pr_summary_info["clutter"]:
                    summary_clutter_correct += 1

            if gt_summary_info["count"] is not None:
                summary_count_total += 1
                if gt_summary_info["count"] == pr_summary_info["count"]:
                    summary_count_correct += 1

            if gt_summary_info["has_moving"] is not None:
                summary_motion_total += 1
                if gt_summary_info["has_moving"] == pr_summary_info["has_moving"]:
                    summary_motion_correct += 1

            dprec, drec, df1 = f1_from_sets(gt_summary_info["directions"], pr_summary_info["directions"])
            mprec, mrec, mf1 = f1_from_sets(gt_summary_info["motions"], pr_summary_info["motions"])

            summary_dir_prec_list.append(dprec)
            summary_dir_rec_list.append(drec)
            summary_dir_f1_list.append(df1)

            summary_mot_prec_list.append(mprec)
            summary_mot_rec_list.append(mrec)
            summary_mot_f1_list.append(mf1)
        else:
            gt_summary_info = {}
            pr_summary_info = parse_summary_info(pred_summary_text) if pred_summary_text else {}

        debug_row = {
            "id": item.get("id", None),
            "image": img_str,
            "gt_text_full": full_gt_text,
            "pred_text_full": pred_text,
            "gt_summary_text": gt_summary_text,
            "pred_summary_text": pred_summary_text,
            "gt_detail_text": gt_detail_text,
            "pred_detail_text": pred_detail_text,
            "gt_summary_parsed": {
                **gt_summary_info,
                "directions": sorted(list(gt_summary_info["directions"])) if "directions" in gt_summary_info else [],
                "motions": sorted(list(gt_summary_info["motions"])) if "motions" in gt_summary_info else [],
            },
            "pred_summary_parsed": {
                **pr_summary_info,
                "directions": sorted(list(pr_summary_info["directions"])) if "directions" in pr_summary_info else [],
                "motions": sorted(list(pr_summary_info["motions"])) if "motions" in pr_summary_info else [],
            },
            "gt_parsed": gt_targets,
            "pred_parsed": pr_targets,
            "n_gt": len(gt_targets),
            "n_pred": len(pr_targets),
        }

        with open(pred_jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(debug_row, ensure_ascii=False) + "\n")

        if total_used <= 3:
            print("\n--- Example ---")
            print("IMG :", img_path)
            print("GT FULL :", full_gt_text)
            print("PRED FULL:", pred_text)
            print("GT SUMMARY :", gt_summary_text)
            print("PR SUMMARY :", pred_summary_text)
            print("GT DETAIL :", gt_detail_text)
            print("PR DETAIL :", pred_detail_text)
            print("GT_SUM_PARSED :", debug_row["gt_summary_parsed"])
            print("PR_SUM_PARSED :", debug_row["pred_summary_parsed"])
            print("GT_PARSED :", gt_targets)
            print("PR_PARSED :", pr_targets)

    # aggregate
    count_acc = count_correct / max(count_total, 1)

    def _mean(xs: List[float]) -> float:
        return sum(xs) / max(len(xs), 1)

    relaxed_detail_jaccard = _mean(relaxed_detail_jaccard_list)
    relaxed_detail_direction_f1 = _mean(relaxed_detail_dir_f1_list)
    relaxed_detail_motion_f1 = _mean(relaxed_detail_mot_f1_list)
    relaxed_dir_presence = _mean(relaxed_dir_presence_list)
    relaxed_mot_presence = _mean(relaxed_mot_presence_list)
    relaxed_dist_presence = _mean(relaxed_dist_presence_list)
    relaxed_triplet_presence = _mean(relaxed_triplet_presence_list)

    summary_exact = sum(summary_exact_list) / max(len(summary_exact_list), 1)
    summary_jaccard = sum(summary_jaccard_list) / max(len(summary_jaccard_list), 1)

    summary_clutter_acc = summary_clutter_correct / max(summary_clutter_total, 1)
    summary_count_acc = summary_count_correct / max(summary_count_total, 1)
    summary_motion_acc = summary_motion_correct / max(summary_motion_total, 1)

    summary_dir_prec = sum(summary_dir_prec_list) / max(len(summary_dir_prec_list), 1)
    summary_dir_rec = sum(summary_dir_rec_list) / max(len(summary_dir_rec_list), 1)
    summary_dir_f1 = sum(summary_dir_f1_list) / max(len(summary_dir_f1_list), 1)

    summary_mot_prec = sum(summary_mot_prec_list) / max(len(summary_mot_prec_list), 1)
    summary_mot_rec = sum(summary_mot_rec_list) / max(len(summary_mot_rec_list), 1)
    summary_mot_f1 = sum(summary_mot_f1_list) / max(len(summary_mot_f1_list), 1)

    metrics = {
        "val_jsonl": str(VAL_JSONL).replace("\\", "/"),
        "total_samples_used": total_used,
        "bad_images_skipped": bad_images,

        "count_accuracy": round(count_acc, 4),

        "relaxed_detail_jaccard": round(relaxed_detail_jaccard, 4),
        "relaxed_detail_direction_f1": round(relaxed_detail_direction_f1, 4),
        "relaxed_detail_motion_f1": round(relaxed_detail_motion_f1, 4),
        "relaxed_dir_presence_recall": round(relaxed_dir_presence, 4),
        "relaxed_mot_presence_recall": round(relaxed_mot_presence, 4),
        "relaxed_dist_presence_recall": round(relaxed_dist_presence, 4),
        "relaxed_triplet_presence_recall": round(relaxed_triplet_presence, 4),
        "relaxed_dist_tolerance_m": RELAXED_DIST_TOL,

        "summary_exact_match": round(summary_exact, 4),
        "summary_jaccard": round(summary_jaccard, 4),
        "summary_clutter_accuracy": round(summary_clutter_acc, 4),
        "summary_count_accuracy": round(summary_count_acc, 4),
        "summary_motion_flag_accuracy": round(summary_motion_acc, 4),
        "summary_direction_precision": round(summary_dir_prec, 4),
        "summary_direction_recall": round(summary_dir_rec, 4),
        "summary_direction_f1": round(summary_dir_f1, 4),
        "summary_motion_precision": round(summary_mot_prec, 4),
        "summary_motion_recall": round(summary_mot_rec, 4),
        "summary_motion_f1": round(summary_mot_f1, 4),

        "predictions_jsonl": str(pred_jsonl_path).replace("\\", "/"),
    }

    json_path = OUT_DIR / "metrics.json"
    txt_path = OUT_DIR / "metrics.txt"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("Evaluation results (semantic-relaxed)\n")
        f.write("====================================\n")
        f.write(f"Total samples used : {total_used}\n")
        f.write(f"Bad images skipped : {bad_images}\n\n")

        f.write("[Detail — count accuracy + relaxed]\n")
        f.write(f"Count Accuracy         : {count_acc:.4f}\n\n")

        f.write("[Relaxed detail — no Target-ID alignment]\n")
        f.write(f"Detail Jaccard         : {relaxed_detail_jaccard:.4f}\n")
        f.write(f"Detail Direction F1    : {relaxed_detail_direction_f1:.4f} (set over caption)\n")
        f.write(f"Detail Motion F1       : {relaxed_detail_motion_f1:.4f} (set over caption)\n")
        f.write(
            f"Dir presence recall    : {relaxed_dir_presence:.4f} "
            "(each GT target if its dir appears anywhere)\n"
        )
        f.write(
            f"Mot presence recall    : {relaxed_mot_presence:.4f} "
            "(each GT target if its motion appears anywhere)\n"
        )
        f.write(
            f"Dist presence recall   : {relaxed_dist_presence:.4f} "
            f"(±{RELAXED_DIST_TOL:.0f} m bag match)\n"
        )
        f.write(
            f"Triplet presence recall: {relaxed_triplet_presence:.4f} "
            "(dir+mot global + dist bag)\n\n"
        )

        f.write("[Scenario Summary Metrics]\n")
        f.write(f"Summary Exact Match    : {summary_exact:.4f}\n")
        f.write(f"Summary Jaccard        : {summary_jaccard:.4f}\n")
        f.write(f"Summary Clutter Acc    : {summary_clutter_acc:.4f}\n")
        f.write(f"Summary Count Acc      : {summary_count_acc:.4f}\n")
        f.write(f"Summary Motion Flag Acc: {summary_motion_acc:.4f}\n")
        f.write(f"Summary Dir Precision  : {summary_dir_prec:.4f}\n")
        f.write(f"Summary Dir Recall     : {summary_dir_rec:.4f}\n")
        f.write(f"Summary Dir F1         : {summary_dir_f1:.4f}\n")
        f.write(f"Summary Mot Precision  : {summary_mot_prec:.4f}\n")
        f.write(f"Summary Mot Recall     : {summary_mot_rec:.4f}\n")
        f.write(f"Summary Mot F1         : {summary_mot_f1:.4f}\n")

        f.write("\nSaved:\n")
        f.write(f"  {json_path}\n")
        f.write(f"  {txt_path}\n")
        f.write(f"  {pred_jsonl_path}\n")

    print("\n====================")
    print(json.dumps(metrics, indent=2))
    print("====================\n")


if __name__ == "__main__":
    main(max_eval=None)