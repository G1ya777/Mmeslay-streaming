#!/usr/bin/env python3
"""Prepare Kabyle Common Voice for icefall Zipformer fine-tuning.

Four sources:

  --source hf   the cleaned, speaker-disjoint subset (~23 h of training audio)
                from Hugging Face. Small and easy: start here.
  --source huge the ~520 h dataset for training, with each sentence kept once,
                plus the same dev and test sets as --source hf. No sentence or
                speaker of dev/test is left in train.
  --source cv   a full Common Voice release you downloaded and extracted,
                i.e. the folder that holds validated.tsv, dev.tsv, test.tsv
                and clips/. Pass it with --cv-dir.

  --source csv  your own files: --train-csv, --dev-csv, --test-csv and
                --audio-dir. Each CSV/TSV needs a header with an audio column
                (path, audio, file or filename) and a text column (sentence,
                text, transcription or transcript). A speaker column
                (client_id, speaker or speaker_id) is optional.

Writes:
  data/fbank/kab_cuts_{train,dev,test}.jsonl.gz   lhotse cuts + 80-dim fbank
  data/lang_bpe_250/{bpe.model,tokens.txt}        Kabyle vocabulary
"""

import argparse
import csv
import logging
import random
import re
import shutil
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Letters allowed in the output. Edit this if you want a different orthography.
KABYLE_LETTERS = set("abcdefghijklmnopqrstuvwxyz" "čḍǧɣḥɛṛṣṭẓţ")

# Look-alike characters people type instead of the standard Kabyle letters.
LOOKALIKES = {
    "ε": "ɛ", "ϵ": "ɛ", "σ": "ɛ", "ς": "ɛ", "є": "ɛ", "ԑ": "ɛ",
    "γ": "ɣ", "ɤ": "ɣ",
    "ğ": "ǧ", "ț": "ţ", "ż": "ẓ", "ş": "ṣ", "ș": "ṣ",
    "’": "'", "‘": "'", "ʼ": "'", "`": "'", "´": "'",
    "‐": "-", "‑": "-", "–": "-", "—": " ", "−": "-",
}  # fmt: skip


def normalize(text: str, hyphens: str = "keep"):
    """Return cleaned lowercase text, or None if the sentence is unusable."""
    text = unicodedata.normalize("NFC", text).lower()
    text = unicodedata.normalize("NFC", text)
    text = "".join(LOOKALIKES.get(c, c) for c in text)

    out = []
    for c in text:
        if c in KABYLE_LETTERS or c in "'-":
            out.append(c)
        elif c.isdigit():
            return None  # we cannot know how a number was read aloud
        elif c.isalpha():
            # é -> e, ï -> i ... ; reject anything that is still not Latin
            base = unicodedata.normalize("NFD", c)[0]
            if base not in KABYLE_LETTERS:
                return None
            out.append(base)
        elif unicodedata.combining(c):
            continue
        else:
            out.append(" ")  # punctuation
    text = "".join(out)

    if hyphens == "space":
        text = text.replace("-", " ")
    # drop hyphens and apostrophes that are not inside a word
    text = re.sub(r"(?<!\w)['-]+|['-]+(?!\w)", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text or None


# --------------------------------------------------------------------------
# Loading: both loaders return {split: [(id, audio_path, text, speaker)]}
# --------------------------------------------------------------------------
def load_hf(name: str, audio_dir: Path, splits=("train", "dev", "test")):
    from datasets import Audio, load_dataset

    ds = load_dataset(name)
    names = {"train": "train", "test": "test"}
    names["dev"] = "dev" if "dev" in ds else "validation"

    result = {}
    for split in splits:
        hf_split = names[split]
        # decode=False hands us the original bytes, so no audio codec is needed
        d = ds[hf_split].cast_column("audio", Audio(decode=False))
        out_dir = audio_dir / split
        out_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        for i, r in enumerate(d):
            audio = r["audio"]
            suffix = Path(audio.get("path") or "x.wav").suffix or ".wav"
            path = out_dir / f"{i:07d}{suffix}"
            if not path.exists():
                if audio.get("bytes"):
                    path.write_bytes(audio["bytes"])
                else:
                    shutil.copyfile(audio["path"], path)
            rows.append((f"{split}-{i:07d}", path, r["transcription"], r["client_id"]))
        result[split] = rows
    return result


def sentence_key(text: str):
    """Same words = same sentence, with or without hyphens and punctuation."""
    return normalize(text, hyphens="space")


def load_huge(name: str, eval_name: str, audio_dir: Path, num_jobs: int):
    """Train on `name`, one clip per sentence; dev and test come from `eval_name`.

    When several people read a sentence, keep the speaker who has the smallest
    share of the whole dataset. If that clip is unusable, try the next speaker.
    """
    from datasets import Audio, load_dataset
    from lhotse import Recording

    result = load_hf(eval_name, audio_dir, splits=("dev", "test"))
    held = result["dev"] + result["test"]
    held_speakers = {r[3] for r in held}
    held_text = {sentence_key(r[2]) for r in held}

    ds = load_dataset(name, split="train")
    texts, speakers = list(ds["transcription"]), list(ds["client_id"])
    clips = Counter(speakers)  # share of the whole dataset, before any filtering
    found = held_speakers & set(clips)
    logging.info(f"{len(found)} of {len(held_speakers)} dev/test speakers are in {name}")
    if not found:
        raise SystemExit(
            "No dev/test speaker was found in the big dataset. The two datasets "
            "probably use different speaker ids, so overlap cannot be ruled out."
        )

    dropped, candidates = Counter(), defaultdict(list)
    for i, (text, speaker) in enumerate(zip(texts, speakers)):
        key = sentence_key(text)
        if key is None:
            dropped["unusable text"] += 1
        elif speaker in held_speakers:
            dropped["dev/test speaker"] += 1
        elif key in held_text:
            dropped["dev/test sentence"] += 1
        else:
            candidates[key].append(i)
    logging.info(f"{len(ds)} clips, removed: {dict(dropped)}")
    logging.info(f"{len(candidates)} different sentences left")
    for c in candidates.values():
        c.sort(key=lambda i: (clips[speakers[i]], speakers[i], i))

    out_dir = audio_dir / "train"
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = ds.cast_column("audio", Audio(decode=False))

    def usable(item):
        try:
            return 1.0 <= Recording.from_file(item[1]).duration <= 20.0
        except Exception:
            return False

    rows, todo, rank = [], list(candidates.values()), 0
    while todo:
        chosen = {c[rank]: c for c in todo}
        order = sorted(chosen)
        items = []
        for i, r in zip(order, ds.select(order)):
            audio = r["audio"]
            suffix = Path(audio.get("path") or "x.mp3").suffix or ".mp3"
            path = out_dir / f"{i:07d}{suffix}"
            if not path.exists():
                if audio.get("bytes"):
                    path.write_bytes(audio["bytes"])
                else:
                    shutil.copyfile(audio["path"], path)
            items.append((i, path))
        todo = []
        with ThreadPoolExecutor(num_jobs) as ex:
            for (i, path), ok in zip(items, ex.map(usable, items)):
                if ok:
                    rows.append((f"train-{i:07d}", path, texts[i], speakers[i]))
                else:
                    path.unlink()
                    if len(chosen[i]) > rank + 1:
                        todo.append(chosen[i])
        rank += 1

    keys = [sentence_key(r[2]) for r in rows]
    assert len(keys) == len(set(keys)), "a sentence was kept twice"
    assert not held_text & set(keys), "a dev/test sentence is in train"
    assert not held_speakers & {r[3] for r in rows}, "a dev/test speaker is in train"
    kept = Counter(r[3] for r in rows)
    logging.info(
        f"Kept {len(rows)} clips, one per sentence, from {len(kept)} speakers. "
        f"Biggest speaker: {100 * max(kept.values()) / len(rows):.1f}% "
        f"(was {100 * max(clips.values()) / len(texts):.1f}% of the full dataset)"
    )
    result["train"] = rows
    return result


def load_cv(cv_dir: Path):
    def read(name):
        with open(cv_dir / f"{name}.tsv", encoding="utf-8") as f:
            return [
                (Path(r["path"]).stem, cv_dir / "clips" / r["path"], r["sentence"], r["client_id"])
                for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
            ]

    dev, test = read("dev"), read("test")
    # The official train.tsv leaves out many good clips. Use every validated
    # clip whose speaker AND sentence do not occur in dev/test.
    held_speakers = {r[3] for r in dev + test}
    held_text = {normalize(r[2]) for r in dev + test}
    train = [
        r
        for r in read("validated")
        if r[3] not in held_speakers and normalize(r[2]) not in held_text
    ]
    return {"train": train, "dev": dev, "test": test}


def load_csv(csv_paths, audio_dir: Path):
    columns = {
        "audio": ("path", "audio", "file", "filename"),
        "text": ("sentence", "text", "transcription", "transcript"),
        "speaker": ("client_id", "speaker", "speaker_id"),
    }
    result, speakers = {}, {}
    for split, csv_path in csv_paths.items():
        with open(csv_path, encoding="utf-8-sig", newline="") as f:
            header = f.readline()
            f.seek(0)
            sep = max("\t;,|", key=header.count)
            # Common Voice style TSVs contain bare quotes that are not quoting
            quoting = csv.QUOTE_NONE if sep == "\t" else csv.QUOTE_MINIMAL
            reader = csv.DictReader(f, delimiter=sep, quoting=quoting)
            found = {(n or "").strip().lower(): n for n in reader.fieldnames or []}
            col = {k: next((found[n] for n in names if n in found), None)
                   for k, names in columns.items()}  # fmt: skip
            for k in ("audio", "text"):
                if col[k] is None:
                    raise SystemExit(
                        f"{csv_path}: no {k} column. Expected one of "
                        f"{columns[k]}, found {reader.fieldnames}"
                    )
            rows = []
            for i, r in enumerate(reader):
                uid = f"{split}-{i:07d}"
                # an absolute path in the CSV ignores audio_dir
                path = audio_dir / (r[col["audio"]] or "").strip()
                speaker = r[col["speaker"]] if col["speaker"] else uid
                rows.append((uid, path, r[col["text"]] or "", speaker))
        missing = [r[1] for r in rows if not r[1].is_file()]
        if missing:
            logging.warning(
                f"{split}: {len(missing)} of {len(rows)} audio files not found, "
                f"e.g. {missing[0]}"
            )
        if col["speaker"]:
            speakers[split] = {r[3] for r in rows}
        result[split] = rows
    for split in ("dev", "test"):
        shared = speakers.get("train", set()) & speakers.get(split, set())
        if shared:
            logging.warning(
                f"{len(shared)} speakers are in both train and {split}; "
                f"the {split} score will look better than it really is"
            )
    return result


# --------------------------------------------------------------------------
def build_cuts(rows, args, split):
    from lhotse import CutSet, MonoCut, Recording, SupervisionSegment

    dropped = Counter()

    def one(row):
        uid, path, raw, speaker = row
        text = normalize(raw, args.hyphens)
        if text is None:
            return "unusable text"
        try:
            rec = Recording.from_file(path, recording_id=uid)
        except Exception:
            return "unreadable audio"
        if not 1.0 <= rec.duration <= 20.0:
            return "too short or too long"
        if rec.sampling_rate != 16000:
            rec = rec.resample(16000)
        sup = SupervisionSegment(
            id=uid, recording_id=uid, start=0, duration=rec.duration,
            channel=0, text=text, speaker=speaker, language="Kabyle",
        )  # fmt: skip
        return MonoCut(
            id=uid, start=0, duration=rec.duration, channel=0,
            recording=rec, supervisions=[sup],
        )  # fmt: skip

    cuts = []
    with ThreadPoolExecutor(args.num_jobs) as ex:
        for result in ex.map(one, rows):
            if isinstance(result, str):
                dropped[result] += 1
            else:
                cuts.append(result)

    if not cuts:
        raise SystemExit(f"{split}: no usable clips. Dropped: {dict(dropped)}")
    hours = sum(c.duration for c in cuts) / 3600
    speakers = len({c.supervisions[0].speaker for c in cuts})
    logging.info(
        f"{split}: {len(cuts)} clips, {hours:.1f} h, {speakers} speakers; "
        f"dropped: {dict(dropped) or 'none'}"
    )
    return CutSet.from_cuts(cuts)


def cap_speakers(rows, limit, seed=42):
    """Keep at most `limit` clips per speaker, so a few voices don't dominate."""
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    seen, kept = defaultdict(int), []
    for r in rows:
        if seen[r[3]] < limit:
            seen[r[3]] += 1
            kept.append(r)
    return kept


def drop_overlap(rows, cut_files):
    """Remove clips whose sentence or speaker occurs in the given dev/test cuts."""
    from lhotse import load_manifest_lazy

    sups = [c.supervisions[0] for f in cut_files for c in load_manifest_lazy(f)]
    speakers, texts = {s.speaker for s in sups}, {sentence_key(s.text) for s in sups}
    kept = [r for r in rows if r[3] not in speakers and sentence_key(r[2]) not in texts]
    logging.info(f"train: removed {len(rows) - len(kept)} clips that overlap dev/test")
    return kept


def reuse_bpe(texts, src: Path, lang_dir: Path):
    """Keep the vocabulary of an already trained model."""
    import sentencepiece as spm

    lang_dir.mkdir(parents=True, exist_ok=True)
    for name in ("bpe.model", "tokens.txt"):
        shutil.copyfile(src / name, lang_dir / name)
    sp = spm.SentencePieceProcessor(model_file=str(lang_dir / "bpe.model"))
    unknown = sum(sp.unk_id() in sp.encode(t) for t in texts)
    logging.info(f"Reusing the {sp.get_piece_size()} tokens of {src}")
    if unknown:
        logging.warning(f"{unknown} train sentences have letters it does not know")


def add_replay(cuts, path: Path, hours: float):
    """Add a random `hours` of the earlier training data, against forgetting."""
    from lhotse import CutSet, load_manifest

    old = list(load_manifest(path))
    random.Random(42).shuffle(old)
    picked, seconds = [], 0.0
    for c in old:
        if seconds >= hours * 3600:
            break
        picked.append(c.with_id(f"replay-{c.id}"))
        seconds += c.duration
    logging.info(f"train: added {len(picked)} earlier clips, {seconds / 3600:.1f} h")
    mixed = list(cuts) + picked
    random.Random(42).shuffle(mixed)
    return CutSet.from_cuts(mixed)


def train_bpe(texts, lang_dir: Path, vocab_size: int):
    import sentencepiece as spm

    lang_dir.mkdir(parents=True, exist_ok=True)
    # Train on the list of distinct words, not on the sentences. Common Voice
    # repeats the same names and words thousands of times, and each of them would
    # otherwise become a token of its own. Counting every word once makes the
    # tokens reusable pieces (prefixes, suffixes, syllables) instead.
    words = sorted({w for t in texts for w in t.split()})
    word_list = lang_dir / "words.txt"
    word_list.write_text("\n".join(words) + "\n", encoding="utf-8")
    # Same special symbols as icefall's local/train_bpe_model.py
    spm.SentencePieceTrainer.train(
        input=str(word_list), model_prefix=str(lang_dir / "bpe"),
        vocab_size=vocab_size, model_type="unigram", character_coverage=1.0,
        user_defined_symbols=["<blk>", "<sos/eos>"], unk_id=2, bos_id=-1, eos_id=-1,
        # By default sentencepiece cuts at every hyphen, so "-" can only be a
        # token by itself. This allows tokens like -d, -nni, -is, -nsen.
        split_by_unicode_script=False,
        # No whole long words, even with little data ("▁" counts as one letter).
        max_sentencepiece_length=7,
    )  # fmt: skip
    sp = spm.SentencePieceProcessor(model_file=str(lang_dir / "bpe.model"))
    with open(lang_dir / "tokens.txt", "w", encoding="utf-8") as f:
        for i in range(sp.get_piece_size()):
            f.write(f"{sp.id_to_piece(i)} {i}\n")

    pieces = [sp.id_to_piece(i) for i in range(sp.get_piece_size())]
    hyphen = [x for x in pieces if "-" in x]
    logging.info(f"{len(pieces)} tokens from {len(words)} distinct words")
    logging.info(f"{len(hyphen)} tokens with a hyphen: {' '.join(hyphen)}")
    logging.info(f"Longest tokens: {' '.join(sorted(pieces[3:], key=len)[-15:])}")


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--source", choices=["hf", "huge", "cv", "csv"], default="hf")
    p.add_argument("--hf-name", default="boffire/common-voice-scripted-speech-kab-26")
    p.add_argument("--huge-name", default="taqbaylit/common-voice-scripted-speech-kab-26-huge")
    p.add_argument("--cv-dir", type=Path)
    for split in ("train", "dev", "test"):
        p.add_argument(f"--{split}-csv", type=Path)
    p.add_argument("--audio-dir", type=Path, help="folder the CSV paths start from")
    p.add_argument("--out-dir", type=Path, default=Path("data"))
    p.add_argument("--vocab-size", type=int, default=250)
    p.add_argument("--num-jobs", type=int, default=8)
    p.add_argument("--max-per-speaker", type=int, default=0, help="0 = no limit")
    p.add_argument(
        "--hyphens", choices=["keep", "space"], default="keep",
        help="keep: 'yenna-d' stays one word; space: becomes 'yenna d'",
    )  # fmt: skip
    p.add_argument("--reuse-lang", type=Path, help="lang folder whose tokens to keep")
    p.add_argument("--exclude-cuts", type=Path, nargs="*", default=[],
                   help="dev/test cuts that train must not overlap")  # fmt: skip
    p.add_argument("--replay-cuts", type=Path, help="earlier train cuts to mix in")
    p.add_argument("--replay-hours", type=float, default=0)
    args = p.parse_args()
    if args.source == "cv" and args.cv_dir is None:
        p.error("--source cv needs --cv-dir")
    csv_paths = {"train": args.train_csv, "dev": args.dev_csv, "test": args.test_csv}
    if args.source == "csv" and not (args.audio_dir and all(csv_paths.values())):
        p.error("--source csv needs --train-csv, --dev-csv, --test-csv and --audio-dir")

    from lhotse import Fbank, FbankConfig, LilcomChunkyWriter

    fbank_dir = args.out_dir / "fbank"
    fbank_dir.mkdir(parents=True, exist_ok=True)

    if args.source == "hf":
        splits = load_hf(args.hf_name, args.out_dir / "audio")
    elif args.source == "huge":
        splits = load_huge(
            args.huge_name, args.hf_name, args.out_dir / "audio", args.num_jobs
        )
    elif args.source == "cv":
        splits = load_cv(args.cv_dir)
    else:
        splits = load_csv(csv_paths, args.audio_dir)
    if args.exclude_cuts:
        splits["train"] = drop_overlap(splits["train"], args.exclude_cuts)
    if args.max_per_speaker:
        splits["train"] = cap_speakers(splits["train"], args.max_per_speaker)

    extractor = Fbank(FbankConfig(num_mel_bins=80))
    for split in ("train", "dev", "test"):
        cuts = build_cuts(splits[split], args, split)
        if split == "train":
            texts = [c.supervisions[0].text for c in cuts]
            lang_dir = args.out_dir / f"lang_bpe_{args.vocab_size}"
            if args.reuse_lang:
                reuse_bpe(texts, args.reuse_lang, lang_dir)
            else:
                train_bpe(texts, lang_dir, args.vocab_size)
            cuts = cuts.to_eager().shuffle(random.Random(42))
        cuts = cuts.compute_and_store_features(
            extractor=extractor,
            storage_path=str(fbank_dir / f"kab_feats_{split}"),
            num_jobs=args.num_jobs,
            storage_type=LilcomChunkyWriter,
        )
        if split == "train" and args.replay_hours > 0:
            cuts = add_replay(cuts, args.replay_cuts, args.replay_hours)
        cuts.to_file(fbank_dir / f"kab_cuts_{split}.jsonl.gz")
    logging.info(f"Done. Everything is in {args.out_dir}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    main()
