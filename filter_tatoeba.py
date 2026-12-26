#!/usr/bin/env python3
"""Clean and filter the Kabyle sentences of Tatoeba, e.g. for a language model.

  pip install fasttext-wheel scipy
  python filter_tatoeba.py --out-dir data_tatoeba \
    --heldout data_huge/fbank/kab_cuts_dev.jsonl.gz data_huge/fbank/kab_cuts_test.jsonl.gz

Keep prepare_kabyle.py next to this file: the final text is normalized by the
same function as the speech transcripts.

Steps, in this order. Every removed sentence is listed with its reason.
  1. characters  look-alikes -> Kabyle letters, foreign accents -> base letters
  2. language    GlotLID v3 must say kab_Latn with a score >= 0.95
  3. unusable    digits or letters outside the Kabyle alphabet
  4. duplicate   same words as an earlier sentence
  5. heldout     same as, similar to, or containing a dev/test sentence
  6. similar     too close to a sentence that was already kept

Similarity is the share of 3-letter sequences two sentences have in common
(Jaccard: 1 = identical, 0 = nothing), ignoring case, punctuation and hyphens.

Writes to --out-dir:
  sentences.txt   one normalized sentence per line, written like the transcripts
  sentences.tsv   Tatoeba id, cleaned original spelling, normalized text
  rejected.tsv    id, reason, detail, text, and the sentence it was too close to
  report.json     counts, settings and checksums
"""

import argparse
import bz2
import gzip
import hashlib
import json
import logging
import re
import sys
import unicodedata
import urllib.request
import zlib
from collections import Counter
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

from prepare_kabyle import normalize, sentence_key

URL = "https://downloads.tatoeba.org/exports/per_language/kab/kab_sentences.tsv.bz2"
LABEL = "__label__kab_Latn"

# Lower-case look-alikes; capitals are added below. prepare_kabyle.normalize
# handles accents such as é, ï, ñ or ç, so they are not repeated here.
CHARACTERS = {
    # Greek
    "ε": "ɛ", "ϵ": "ɛ", "έ": "ɛ", "σ": "ɛ", "ς": "ɛ", "γ": "ɣ", "ο": "o", "α": "a",
    # Cyrillic
    "є": "ɛ", "ԑ": "ɛ", "а": "a", "е": "e", "о": "o", "р": "p", "с": "c",
    "у": "y", "х": "x", "і": "i", "ѕ": "s", "ј": "j",
    # Other Latin letters
    "ɤ": "ɣ", "ğ": "ǧ", "ġ": "ǧ", "ı": "i", "ş": "ṣ", "ș": "ṣ", "ț": "ţ", "ż": "ẓ",
    "đ": "ḍ", "ħ": "ḥ", "œ": "oe", "æ": "ae",
}  # fmt: skip
CHARACTERS.update(
    {k.upper(): v.upper() for k, v in list(CHARACTERS.items()) if len(k.upper()) == 1 and k.upper() != k}
)
# Capitals whose shape, not their lower case, says what was meant
CHARACTERS.update({"Σ": "Ɛ", "I": "I", "İ": "I"})
CHARACTERS.update({c: "'" for c in "’‘ʼ`´"})
CHARACTERS.update({c: "-" for c in "‐‑‒–−"})
CHARACTERS.update({c: " " for c in "\u00a0\u202f\u2009"})
CHARACTERS.update({c: "" for c in "\u200b\u200c\u200d\u2060\ufeff\u00ad"})


def clean(text):
    text = unicodedata.normalize("NFC", text)
    text = "".join(CHARACTERS.get(c, c) for c in text)
    text = re.sub(r"(?<=\w)[°ʷ]", "", text)  # labialized letters: ag°em -> agem
    return re.sub(r"\s+", " ", text).strip()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def open_text(path):
    opener = {".bz2": bz2.open, ".gz": gzip.open}.get(Path(path).suffix, open)
    return opener(path, "rt", encoding="utf-8")


def read_tatoeba(path):
    """Lines are 'id <tab> kab <tab> text', or just the text."""
    rows = []
    with open_text(path) as f:
        for n, line in enumerate(f, 1):
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3:
                if parts[1] == "kab":
                    rows.append((parts[0], parts[2]))
            elif parts[-1].strip():
                rows.append((parts[0] if len(parts) == 2 else str(n), parts[-1]))
    return rows


def read_heldout(paths):
    """lhotse cuts (.jsonl or .jsonl.gz) or plain text, one sentence per line."""
    texts = []
    for path in paths:
        with open_text(path) as f:
            for line in f:
                if ".jsonl" in path.name:
                    texts += [s["text"] for s in json.loads(line)["supervisions"]]
                else:
                    texts.append(line)
    return sorted({k for k in map(sentence_key, texts) if k})


def kabyle_scores(texts, model_path):
    import fasttext

    if model_path is None:
        from huggingface_hub import hf_hub_download

        model_path = hf_hub_download("cis-lmu/glotlid", "model_v3.bin")
    model = fasttext.load_model(str(model_path))
    if LABEL not in model.get_labels():
        raise SystemExit(f"{model_path} has no label {LABEL}")
    # model.predict() crashes with numpy 2, so call the function underneath it
    out = []
    for t in texts:
        best = model.f.predict(t.replace("\n", " ") + "\n", 1, 0.0, "strict")
        out.append(best[0] if best else (0.0, "none"))
    return out, sha256(model_path)


def trigrams(keys):
    """Return (flat, start): the distinct 3-letter sequences of every sentence."""
    flat, start = [], [0]
    for k in keys:
        k = f" {k} "
        grams = {zlib.crc32(k[i : i + 3].encode()) for i in range(len(k) - 2)}
        flat.extend(grams)
        start.append(len(flat))
    return np.array(flat, dtype=np.uint64), np.array(start)


def close_to_heldout(keys, heldout, threshold, contained):
    """Exact comparison of every sentence with every dev/test sentence."""
    from scipy.sparse import csr_matrix

    flat_a, start_a = trigrams(keys)
    flat_b, start_b = trigrams(heldout)
    vocab, ids = np.unique(np.concatenate([flat_a, flat_b]), return_inverse=True)

    def matrix(columns, start):
        ones = np.ones(len(columns), np.int32)
        return csr_matrix((ones, columns, start), (len(start) - 1, len(vocab)))

    a, b = matrix(ids[: len(flat_a)], start_a), matrix(ids[len(flat_a) :], start_b).T.tocsr()
    size_a, size_b = np.diff(start_a), np.diff(start_b)
    long_enough = np.array([len(h.split()) >= 4 for h in heldout])
    found = {}
    for lo in range(0, len(keys), 5000):
        m = (a[lo : lo + 5000] @ b).tocoo()
        row, col, shared = m.row + lo, m.col, m.data
        jaccard = shared / (size_a[row] + size_b[col] - shared)
        inside = np.where(long_enough[col], shared / size_b[col], 0)
        for hit, score, name in (
            (inside >= contained, inside, "contains"),
            (jaccard >= threshold, jaccard, "similar"),
        ):
            for r, c, s in zip(row[hit], col[hit], score[hit]):
                if name == "similar" or r not in found:
                    if r not in found or found[r][0] != name or s > found[r][1]:
                        found[int(r)] = (name, float(s), heldout[c])
    return found


def near_duplicates(keys, threshold, bands=24, rows=4, seed=42):
    """Keep the first sentence of every group of similar ones.

    MinHash proposes the pairs; the real similarity then decides, so nothing is
    removed by mistake. At 0.7, over 99% of the similar pairs are proposed.
    """
    flat, start = trigrams(keys)
    n = len(keys)
    rng = np.random.default_rng(seed)
    prime = (1 << 31) - 1
    base = flat % prime
    links = []
    for _ in range(bands):
        band = np.zeros(n, np.uint64)
        for _ in range(rows):
            a, b = rng.integers(1, prime, 2, dtype=np.uint64)
            low = np.minimum.reduceat((base * a + b) % prime, start[:-1])
            band = band * np.uint64(1099511628211) + low
        _, bucket, count = np.unique(band, return_inverse=True, return_counts=True)
        bucket = np.where(count[bucket] > 1, bucket, -1)  # alone: nothing to compare
        links.append((bucket.tolist(), {}))

    found = {}
    for i in range(n):
        candidates = set()
        for bucket, members in links:
            if bucket[i] >= 0:
                candidates.update(members.get(bucket[i], ()))
        if candidates:
            mine = set(flat[start[i] : start[i + 1]].tolist())
            for c in sorted(candidates):
                size = int(start[c + 1] - start[c])
                if min(size, len(mine)) < threshold * max(size, len(mine)):
                    continue
                shared = len(mine.intersection(flat[start[c] : start[c + 1]].tolist()))
                score = shared / (size + len(mine) - shared)
                if score >= threshold:
                    found[i] = ("similar", score, keys[c])
                    break
        if i not in found:
            for bucket, members in links:
                if bucket[i] >= 0:
                    members.setdefault(bucket[i], []).append(i)
    return found


def share(text):
    value = float(text)
    if not 0 < value <= 1:
        raise argparse.ArgumentTypeError("must be above 0 and at most 1")
    return value


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--input", type=Path, help="Tatoeba export; downloaded if not given")
    p.add_argument("--heldout", type=Path, nargs="+", required=True,
                   help="dev and test: lhotse cuts or plain text files")  # fmt: skip
    p.add_argument("--out-dir", type=Path, default=Path("data_tatoeba"))
    p.add_argument("--glotlid", type=Path, help="local model_v3.bin; downloaded if not given")
    p.add_argument("--min-score", type=share, default=0.95, help="GlotLID confidence")
    p.add_argument("--max-similar", type=share, default=0.7,
                   help="remove a sentence this similar to a kept one; lower removes more")  # fmt: skip
    p.add_argument("--max-similar-heldout", type=share, default=0.6,
                   help="the same for dev/test sentences")  # fmt: skip
    p.add_argument("--max-contained", type=share, default=0.9,
                   help="remove if it holds this much of a dev/test sentence of 4+ words")  # fmt: skip
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    heldout = read_heldout(args.heldout)
    if not heldout:
        raise SystemExit("No dev/test sentences were read")
    logging.info(f"{len(heldout)} different dev/test sentences")
    if args.input is None:
        args.input = args.out_dir / "kab_sentences.tsv.bz2"
        if not args.input.exists():
            logging.info(f"Downloading {URL}")
            part = args.input.with_suffix(".part")
            urllib.request.urlretrieve(URL, part)
            part.rename(args.input)

    raw = read_tatoeba(args.input)
    if not raw:
        raise SystemExit(f"No Kabyle sentences in {args.input}")
    counts, rejected = Counter(), []

    def reject(row, reason, detail="", other=""):
        counts[reason] += 1
        rejected.append((row[0], reason, detail, row[1], other))

    rows = [(i, clean(t)) for i, t in raw]
    changed = sum(c != " ".join(t.split()) for (_, t), (_, c) in zip(raw, rows))
    logging.info(f"{len(rows)} sentences; characters fixed in {changed} "
                 f"({100 * changed / len(rows):.2f}%)")  # fmt: skip

    logging.info("Checking the language with GlotLID v3")
    scores, model_sha = kabyle_scores([r[1] for r in rows], args.glotlid)
    kept = []
    for row, (score, label) in zip(rows, scores):
        if label == LABEL and score >= args.min_score:
            kept.append(row)
        else:
            reject(row, "language", f"{label.replace('__label__', '')} {score:.3f}")

    seen, rows = {}, []
    for row in kept:
        text, key = normalize(row[1]), sentence_key(row[1])
        if not text or not key:
            reject(row, "unusable")
        elif key in seen:
            reject(row, "duplicate", "", seen[key])
        else:
            seen[key] = text
            rows.append((*row, text, key))
    logging.info(f"{len(rows)} different Kabyle sentences; comparing with dev/test")

    for reason, search in (
        ("heldout", lambda k: close_to_heldout(k, heldout, args.max_similar_heldout, args.max_contained)),
        ("similar", lambda k: near_duplicates(k, args.max_similar)),
    ):
        found = search([r[3] for r in rows]) if rows else {}
        for i, (kind, score, other) in sorted(found.items()):
            reject(rows[i], reason, f"{kind} {score:.2f}", other)
        rows = [r for i, r in enumerate(rows) if i not in found]
        logging.info(f"{reason}: removed {len(found)}, {len(rows)} left")
    if not rows:
        raise SystemExit("Nothing is left; check rejected settings")

    def write(name, lines):
        with open(args.out_dir / name, "w", encoding="utf-8") as f:
            f.writelines(line + "\n" for line in lines)

    write("sentences.txt", (r[2] for r in rows))
    write("sentences.tsv", ("\t".join(r[:3]) for r in rows))
    write("rejected.tsv", ("\t".join(r) for r in rejected))

    versions = {"python": sys.version.split()[0]}
    for name in ("numpy", "scipy", "fasttext-wheel", "fasttext"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            pass
    report = {
        "read": len(raw), "characters_fixed": changed, "removed": dict(counts),
        "kept": len(rows), "kept_with_hyphen": sum("-" in r[2] for r in rows),
        "settings": {k: str(v) if isinstance(v, Path) else v
                     for k, v in vars(args).items() if k != "heldout"},
        "sha256": {"input": sha256(args.input), "glotlid": model_sha,
                   "script": sha256(__file__),
                   **{str(h): sha256(h) for h in args.heldout}},
        "versions": versions,
    }  # fmt: skip
    write("report.json", [json.dumps(report, indent=2, ensure_ascii=False)])
    logging.info(f"Read {len(raw)}, removed {dict(counts)}, kept {len(rows)}")
    logging.info(f"Results are in {args.out_dir}; look through rejected.tsv before using them")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    main()
