import inspect
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, UnidentifiedImageError
from datasets import load_dataset

from transformers import (
    BlipProcessor,
    BlipForConditionalGeneration,
    TrainingArguments,
    Trainer,
)

from radar_semantics import (
    DIR_CANONICAL,
    MOTION_CANONICAL,
    CLUTTER_LEVELS,
    DIR_TO_ID,
    MOT_TO_ID,
    CLUTTER_TO_ID,
    parse_target_count,
    extract_all_directions,
    extract_all_motions,
    parse_summary_info,
)


# =========================
# Config
# =========================
MODEL_NAME = "Salesforce/blip-image-captioning-base"

DATASET_ROOT = Path("dataset_out")
TRAIN_JSONL = DATASET_ROOT / "jsonl" / "train.jsonl"
VAL_JSONL = DATASET_ROOT / "jsonl" / "val.jsonl"
TEST_JSONL = DATASET_ROOT / "jsonl" / "test.jsonl"  # optional

SCRIPT_DIR = Path(__file__).parent
OUTPUT_DIR = SCRIPT_DIR / "outputs" / "blip-radar-caption"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_TEXT_LEN = 144
IMG_SIZE = 384

DETAIL_ONLY_LABELS = False
FRAME_CAPTION_MARKER = " Frame caption: "
SUMMARY_PREFIX = "Scenario summary: "

LAMBDA_SUMMARY = 0.7
LAMBDA_CONSISTENCY = 0.03
USE_DUAL_SUMMARY_LOSS = True

PER_DEVICE_TRAIN_BS = 8
PER_DEVICE_EVAL_BS = 8
GRAD_ACCUM_STEPS = 1
LR = 4e-5
EPOCHS = 3
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.05

FREEZE_VISION = True
BAD_IMAGE_LOG = OUTPUT_DIR / "bad_images.txt"

# =========================
# Semantic / LBCF-style config
# =========================
NUM_COUNT_CLASSES = 7  # 0..6
LAMBDA_SEM = 0.35
LAMBDA_LBCF = 0.20

COUNT_GOAL_ERR = 0.15
COUNT_REQ_ERR = 0.35

MOVING_GOAL_ERR = 0.10
MOVING_REQ_ERR = 0.25

DIR_GOAL_ERR = 0.18
DIR_REQ_ERR = 0.35

MOT_GOAL_ERR = 0.12
MOT_REQ_ERR = 0.30

REQ_WEIGHT = 8.0


# =========================
# Helpers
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

def safe_load_image(path: str, img_size: int) -> Image.Image | None:
    try:
        if not isinstance(path, str) or len(path.strip()) == 0:
            return None

        bad_chars = ["\x00", "\n", "\r", "\t"]
        for ch in bad_chars:
            path = path.replace(ch, "")

        with Image.open(path) as im:
            im = im.convert("RGB")
            im = im.resize((img_size, img_size), resample=Image.BILINEAR)
            return im

    except (FileNotFoundError, UnidentifiedImageError, OSError, ValueError, SyntaxError):
        return None


def freeze_vision_encoder(model: BlipForConditionalGeneration) -> None:
    if hasattr(model, "vision_model"):
        for p in model.vision_model.parameters():
            p.requires_grad = False


def log_bad_image(path: str) -> None:
    try:
        BAD_IMAGE_LOG.parent.mkdir(parents=True, exist_ok=True)

        safe_path = str(path)

        for ch in ["\x00", "\n", "\r", "\t"]:
            safe_path = safe_path.replace(ch, " ")

        safe_path = safe_path.strip()
        if len(safe_path) == 0:
            safe_path = "<empty_path>"
        if len(safe_path) > 1000:
            safe_path = safe_path[:1000] + " ...[truncated]"

        with open(BAD_IMAGE_LOG, "a", encoding="utf-8", errors="ignore") as f:
            f.write(safe_path.replace("\\", "/") + "\n")

    except Exception as e:
        print(f"⚠️ Failed to log bad image path: {repr(path)} | reason: {e}")


def detail_label_start_index(
    tokenizer,
    full_text: str,
    row_input_ids: torch.Tensor,
    max_length: int,
    pad_token_id: Optional[int],
) -> int:
    if FRAME_CAPTION_MARKER not in full_text:
        return 0
    prefix_str = full_text.split(FRAME_CAPTION_MARKER, 1)[0] + FRAME_CAPTION_MARKER
    enc_pre = tokenizer(
        prefix_str,
        add_special_tokens=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    pref_ids = enc_pre["input_ids"][0]
    row = row_input_ids
    if pad_token_id is not None:
        row = row[row != pad_token_id]
    n = min(pref_ids.shape[0], row.shape[0])
    k = 0
    for j in range(n):
        if int(pref_ids[j].item()) != int(row[j].item()):
            break
        k += 1
    return k


def prefix_token_match_len(
    tokenizer,
    prefix_str: str,
    row_input_ids: torch.Tensor,
    max_length: int,
    pad_token_id: Optional[int],
) -> int:
    enc_pre = tokenizer(
        prefix_str,
        add_special_tokens=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    pref_ids = enc_pre["input_ids"][0]
    row = row_input_ids
    if pad_token_id is not None:
        row = row[row != pad_token_id]
    n = min(pref_ids.shape[0], row.shape[0])
    k = 0
    for j in range(n):
        if int(pref_ids[j].item()) != int(row[j].item()):
            break
        k += 1
    return k


def lbcf_penalty(
    err: torch.Tensor,
    goal_thr: float,
    req_thr: float,
    req_weight: float = REQ_WEIGHT,
) -> torch.Tensor:
    """
    err 越小越好
    goal_thr: should-threshold（更严格）
    req_thr : must-threshold（更宽松，但违反时代价更大）
    """
    goal_pen = F.relu(err - goal_thr).pow(2)
    req_pen = F.relu(err - req_thr).pow(2)
    return goal_pen.mean() + req_weight * req_pen.mean()


def get_pooled_vision_features(model: BlipForConditionalGeneration, pixel_values: torch.Tensor) -> torch.Tensor:
    if FREEZE_VISION:
        with torch.no_grad():
            vision_out = model.vision_model(pixel_values=pixel_values, return_dict=True)
    else:
        vision_out = model.vision_model(pixel_values=pixel_values, return_dict=True)

    if hasattr(vision_out, "pooler_output") and vision_out.pooler_output is not None:
        return vision_out.pooler_output
    return vision_out.last_hidden_state[:, 0]


# =========================
# Data Collator
# =========================
@dataclass
class BlipDataCollator:
    processor: BlipProcessor
    dataset_root: Path
    max_text_len: int = MAX_TEXT_LEN
    img_size: int = IMG_SIZE

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        images: List[Image.Image] = []
        texts: List[str] = []

        count_labels: List[int] = []
        clutter_labels: List[int] = []
        moving_labels: List[float] = []
        dir_targets: List[torch.Tensor] = []
        mot_targets: List[torch.Tensor] = []

        for f in features:
            img_path = resolve_image_path(f["image"], self.dataset_root)
            img = safe_load_image(img_path, self.img_size)

            if img is None:
                log_bad_image(img_path)
                continue

            txt = f.get("text", "")
            meta = f.get("meta", {})

            scenario_summary = ""
            if isinstance(meta, dict):
                scenario_summary = meta.get("scenario_summary", "")

            if not isinstance(txt, str) or len(txt.strip()) == 0:
                txt = "No detectable targets."

            if isinstance(scenario_summary, str) and len(scenario_summary.strip()) > 0:
                full_text = f"Scenario summary: {scenario_summary} Frame caption: {txt}"
            else:
                full_text = txt

            images.append(img)
            texts.append(full_text)

            # ===== semantic labels =====
            scope_text = f"{scenario_summary} {txt}".strip()

            count_val = parse_target_count(txt)
            if count_val < 0:
                sum_info_tmp = parse_summary_info(scenario_summary)
                count_val = sum_info_tmp["count"] if sum_info_tmp["count"] is not None else 0
            count_val = max(0, min(int(count_val), NUM_COUNT_CLASSES - 1))
            count_labels.append(count_val)

            sum_info = parse_summary_info(scenario_summary)

            clutter_labels.append(CLUTTER_TO_ID.get(sum_info["clutter"], -100))
            moving_labels.append(-100.0 if sum_info["has_moving"] is None else float(int(sum_info["has_moving"])))

            dir_vec = torch.zeros(len(DIR_CANONICAL), dtype=torch.float32)
            for d in extract_all_directions(scope_text):
                if d in DIR_TO_ID:
                    dir_vec[DIR_TO_ID[d]] = 1.0
            dir_targets.append(dir_vec)

            mot_vec = torch.zeros(len(MOTION_CANONICAL), dtype=torch.float32)
            for m in extract_all_motions(scope_text):
                if m in MOT_TO_ID:
                    mot_vec[MOT_TO_ID[m]] = 1.0
            mot_targets.append(mot_vec)

        if len(images) == 0:
            images = [Image.new("RGB", (self.img_size, self.img_size))]
            texts = ["No detectable targets."]

            count_labels = [0]
            clutter_labels = [-100]
            moving_labels = [-100.0]
            dir_targets = [torch.zeros(len(DIR_CANONICAL), dtype=torch.float32)]
            mot_targets = [torch.zeros(len(MOTION_CANONICAL), dtype=torch.float32)]

        enc = self.processor(
            images=images,
            text=texts,
            padding="max_length",
            truncation=True,
            max_length=self.max_text_len,
            return_tensors="pt",
        )

        labels_detail = enc["input_ids"].clone()
        pad_id = self.processor.tokenizer.pad_token_id
        if pad_id is not None:
            labels_detail[labels_detail == pad_id] = -100

        if DETAIL_ONLY_LABELS:
            for i, full_text in enumerate(texts):
                if FRAME_CAPTION_MARKER not in full_text:
                    continue
                start = detail_label_start_index(
                    self.processor.tokenizer,
                    full_text,
                    enc["input_ids"][i],
                    self.max_text_len,
                    pad_id,
                )
                if start > 0:
                    labels_detail[i, :start] = -100

        labels_summary = torch.full_like(enc["input_ids"], -100)
        for i, full_text in enumerate(texts):
            if not (full_text.startswith(SUMMARY_PREFIX) and FRAME_CAPTION_MARKER in full_text):
                continue

            pre_detail_text = full_text.split(FRAME_CAPTION_MARKER, 1)[0]
            summary_start = prefix_token_match_len(
                self.processor.tokenizer,
                SUMMARY_PREFIX,
                enc["input_ids"][i],
                self.max_text_len,
                pad_id,
            )
            summary_end = prefix_token_match_len(
                self.processor.tokenizer,
                pre_detail_text,
                enc["input_ids"][i],
                self.max_text_len,
                pad_id,
            )
            if summary_end > summary_start:
                labels_summary[i, summary_start:summary_end] = enc["input_ids"][i, summary_start:summary_end]

        if pad_id is not None:
            labels_summary[labels_summary == pad_id] = -100

        enc["labels"] = labels_detail
        enc["labels_detail"] = labels_detail
        enc["labels_summary"] = labels_summary

        enc["count_label"] = torch.tensor(count_labels, dtype=torch.long)
        enc["clutter_label"] = torch.tensor(clutter_labels, dtype=torch.long)
        enc["moving_label"] = torch.tensor(moving_labels, dtype=torch.float32)
        enc["dir_multihot"] = torch.stack(dir_targets, dim=0)
        enc["mot_multihot"] = torch.stack(mot_targets, dim=0)

        return enc


# =========================
# Trainer
# =========================
class SafeTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        inputs = dict(inputs)
        inputs.pop("num_items_in_batch", None)
        inputs.pop("batch_samples", None)
        inputs.pop("items_in_batch", None)

        labels_detail = inputs.pop("labels_detail", None)
        labels_summary = inputs.pop("labels_summary", None)

        count_label = inputs.pop("count_label", None)
        clutter_label = inputs.pop("clutter_label", None)
        moving_label = inputs.pop("moving_label", None)
        dir_multihot = inputs.pop("dir_multihot", None)
        mot_multihot = inputs.pop("mot_multihot", None)

        # backward-compatible fallback
        if labels_detail is None or labels_summary is None:
            outputs = model(**inputs)
            loss = outputs.loss
            return (loss, outputs) if return_outputs else loss

        inputs.pop("labels", None)

        # ===== caption losses =====
        outputs_detail = model(**inputs, labels=labels_detail)
        loss_detail = outputs_detail.loss

        if USE_DUAL_SUMMARY_LOSS and (labels_summary != -100).any():
            outputs_summary = model(**inputs, labels=labels_summary)
            loss_summary = outputs_summary.loss
            loss_consistency = (loss_summary - loss_detail.detach()) ** 2
        else:
            loss_summary = loss_detail.new_tensor(0.0)
            loss_consistency = loss_detail.new_tensor(0.0)

        # ===== semantic heads =====
        semantic_loss = loss_detail.new_tensor(0.0)
        lbcf_loss = loss_detail.new_tensor(0.0)

        pooled = get_pooled_vision_features(model, inputs["pixel_values"])

        # count
        count_logits = model.count_head(pooled)
        semantic_loss = semantic_loss + F.cross_entropy(count_logits, count_label)

        count_prob = F.softmax(count_logits, dim=-1).gather(1, count_label.unsqueeze(1)).squeeze(1)
        count_err = 1.0 - count_prob
        lbcf_loss = lbcf_loss + lbcf_penalty(count_err, COUNT_GOAL_ERR, COUNT_REQ_ERR)

        # clutter
        valid_clutter = clutter_label >= 0
        if valid_clutter.any():
            clutter_logits = model.clutter_head(pooled[valid_clutter])
            semantic_loss = semantic_loss + F.cross_entropy(
                clutter_logits,
                clutter_label[valid_clutter],
            )

        # moving flag
        valid_moving = moving_label >= 0
        if valid_moving.any():
            moving_logits = model.moving_head(pooled[valid_moving]).squeeze(-1)
            semantic_loss = semantic_loss + F.binary_cross_entropy_with_logits(
                moving_logits,
                moving_label[valid_moving],
            )

            moving_prob = torch.sigmoid(moving_logits)
            moving_err = torch.abs(moving_prob - moving_label[valid_moving])
            lbcf_loss = lbcf_loss + lbcf_penalty(moving_err, MOVING_GOAL_ERR, MOVING_REQ_ERR)

        # direction set
        dir_logits = model.dir_head(pooled)
        semantic_loss = semantic_loss + F.binary_cross_entropy_with_logits(dir_logits, dir_multihot)

        dir_prob = torch.sigmoid(dir_logits)
        dir_err = torch.abs(dir_prob - dir_multihot).mean(dim=-1)
        lbcf_loss = lbcf_loss + lbcf_penalty(dir_err, DIR_GOAL_ERR, DIR_REQ_ERR)

        # motion set
        mot_logits = model.mot_head(pooled)
        semantic_loss = semantic_loss + F.binary_cross_entropy_with_logits(mot_logits, mot_multihot)

        mot_prob = torch.sigmoid(mot_logits)
        mot_err = torch.abs(mot_prob - mot_multihot).mean(dim=-1)
        lbcf_loss = lbcf_loss + lbcf_penalty(mot_err, MOT_GOAL_ERR, MOT_REQ_ERR)

        loss = (
            loss_detail
            + LAMBDA_SUMMARY * loss_summary
            + LAMBDA_CONSISTENCY * loss_consistency
            + LAMBDA_SEM * semantic_loss
            + LAMBDA_LBCF * lbcf_loss
        )
        return (loss, outputs_detail) if return_outputs else loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        inputs = dict(inputs)
        inputs.pop("labels_detail", None)
        inputs.pop("labels_summary", None)
        inputs.pop("count_label", None)
        inputs.pop("clutter_label", None)
        inputs.pop("moving_label", None)
        inputs.pop("dir_multihot", None)
        inputs.pop("mot_multihot", None)
        return super().prediction_step(
            model,
            inputs,
            prediction_loss_only=prediction_loss_only,
            ignore_keys=ignore_keys,
        )


# =========================
# TrainingArguments compatibility
# =========================
def make_training_args() -> TrainingArguments:
    sig = inspect.signature(TrainingArguments.__init__)
    params = sig.parameters.keys()

    kwargs = dict(
        output_dir=str(OUTPUT_DIR),
        per_device_train_batch_size=PER_DEVICE_TRAIN_BS,
        per_device_eval_batch_size=PER_DEVICE_EVAL_BS,
        gradient_accumulation_steps=GRAD_ACCUM_STEPS,
        learning_rate=LR,
        num_train_epochs=EPOCHS,
        warmup_ratio=WARMUP_RATIO,
        weight_decay=WEIGHT_DECAY,
        logging_steps=75,
        save_steps=500,
        save_total_limit=2,
        fp16=torch.cuda.is_available(),
        dataloader_num_workers=0,
        dataloader_pin_memory=torch.cuda.is_available(),
        report_to="none",
        remove_unused_columns=False,
    )

    if "max_grad_norm" in params:
        kwargs["max_grad_norm"] = 1.0

    if "evaluation_strategy" in params:
        kwargs["evaluation_strategy"] = "steps"
        kwargs["eval_steps"] = 1000
    elif "eval_strategy" in params:
        kwargs["eval_strategy"] = "steps"
        kwargs["eval_steps"] = 1000

    return TrainingArguments(**kwargs)


# =========================
# Main
# =========================
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Using device: {device}")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    if BAD_IMAGE_LOG.exists():
        BAD_IMAGE_LOG.unlink()

    data_files = {"train": str(TRAIN_JSONL), "validation": str(VAL_JSONL)}
    if TEST_JSONL.exists():
        data_files["test"] = str(TEST_JSONL)

    dataset = load_dataset("json", data_files=data_files)

    processor = BlipProcessor.from_pretrained(MODEL_NAME)
    model = BlipForConditionalGeneration.from_pretrained(MODEL_NAME).to(device)

    if FREEZE_VISION:
        freeze_vision_encoder(model)
        print("🧊 Vision encoder frozen.")

    # attach semantic heads
    vision_hidden = model.vision_model.config.hidden_size
    model.count_head = nn.Linear(vision_hidden, NUM_COUNT_CLASSES).to(device)
    model.clutter_head = nn.Linear(vision_hidden, len(CLUTTER_LEVELS)).to(device)
    model.moving_head = nn.Linear(vision_hidden, 1).to(device)
    model.dir_head = nn.Linear(vision_hidden, len(DIR_CANONICAL)).to(device)
    model.mot_head = nn.Linear(vision_hidden, len(MOTION_CANONICAL)).to(device)

    collator = BlipDataCollator(
        processor=processor,
        dataset_root=DATASET_ROOT,
        max_text_len=MAX_TEXT_LEN,
        img_size=IMG_SIZE,
    )

    training_args = make_training_args()

    trainer = SafeTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        data_collator=collator,
    )

    print("\n🏋️ Starting training...\n")
    trainer.train()

    final_dir = OUTPUT_DIR / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(final_dir))
    processor.save_pretrained(str(final_dir))

    print(f"\n✅ Training complete. Saved to: {final_dir}")
    if BAD_IMAGE_LOG.exists():
        print(f"⚠️ Some images were skipped (broken/unreadable). Logged to: {BAD_IMAGE_LOG}\n")


if __name__ == "__main__":
    main()