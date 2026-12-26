#!/usr/bin/env bash
# English -> Kabyle transfer learning with a streaming Zipformer (icefall).
#
# Run inside the icefall Docker container (or any machine with CUDA + k2 +
# lhotse), with prepare_kabyle.py and evaluate_int8.py next to this file.
#
#   bash run_kabyle.sh setup      get icefall and the English checkpoint
#   bash run_kabyle.sh prepare    download/prepare Kabyle data
#   bash run_kabyle.sh train      fine-tune
#   bash run_kabyle.sh resume 13  continue from epoch 13 (needs epoch-12.pt)
#   bash run_kabyle.sh export     write int8 files to android_model/
#   bash run_kabyle.sh evaluate   WER of the int8 model on the test set
#
# The ~520 h dataset, one clip per sentence, same dev and test sets. Set
# SOURCE=huge on every command; it has its own data, model and output folders:
#   SOURCE=huge bash run_kabyle.sh prepare
#
# Full Common Voice release instead of the small subset:
#   SOURCE=cv CV_DIR=/data/cv-corpus-26.0/kab EPOCHS=12 bash run_kabyle.sh prepare
#
# Your own files (use absolute paths):
#   SOURCE=csv TRAIN_CSV=/w/data/train.csv DEV_CSV=/w/data/dev.csv \
#   TEST_CSV=/w/data/test.csv AUDIO_DIR=/w/data/audio bash run_kabyle.sh prepare
#
# Second stage: adapt the averaged model to a small dataset, with MUSAN noise:
#   bash run_kabyle.sh musan            download/prepare the noise, once
#   bash run_kabyle.sh adapt-prepare    small dataset + averaged starting model
#   bash run_kabyle.sh adapt            train (adapt-resume N to continue)
#   bash run_kabyle.sh adapt-export     then adapt-evaluate
#   bash run_kabyle.sh adapt-mix 0.3    blend: 30% adapted + 70% starting model
#
# Another vocabulary size: set VOCAB_SIZE=300 (say) on every command, from
# prepare to export, so they all use the same tokens.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
WORK=${WORK:-$HERE/work}
ICEFALL=$WORK/icefall
RECIPE=$ICEFALL/egs/librispeech/ASR
ICEFALL_COMMIT=bd32d39
CKPT_REPO=Zengwei/icefall-asr-librispeech-streaming-zipformer-2023-05-17
CKPT=$WORK/english/exp/pretrained.pt

# Defaults of the adapt-* commands. They ignore SOURCE; TINY picks the dataset.
case ${1:-} in adapt*)
  SOURCE=adapt
  TINY=${TINY:-hf}                    # hf, or csv with TRAIN_CSV, DEV_CSV, ...
  FROM_DATA=${FROM_DATA:-data_huge}   # stage 1: its data, checkpoints and average
  FROM_EXP=${FROM_EXP:-zipformer/exp_kab_huge_bpe${VOCAB_SIZE:-250}}
  FROM_EPOCH=${FROM_EPOCH:-34}
  FROM_AVG=${FROM_AVG:-12}
  REPLAY_HOURS=${REPLAY_HOURS:-0}     # hours of stage 1 clips to mix in
  EPOCHS=${EPOCHS:-10}
  BASE_LR=${BASE_LR:-0.002}           # stage 1 ended near 0.004
  MUSAN=${MUSAN:-1}
  export WARM_STEP=${WARM_STEP:-0}    # the model is trained: no loss warm-up
esac

SOURCE=${SOURCE:-hf}
CV_DIR=${CV_DIR:-}
GPUS=${GPUS:-1}
FP16=${FP16:-1}
EPOCHS=${EPOCHS:-15}
MAX_DURATION=${MAX_DURATION:-400}   # seconds of audio per batch; lower on OOM
BASE_LR=${BASE_LR:-0.02}
MUSAN=${MUSAN:-0}                   # 1 = mix in background noise
SEED=${SEED:-42}
AVG=${AVG:-5}                       # epochs averaged for the final model
CHUNK=${CHUNK:-32}                  # 16 = 320 ms latency, 32 = 640 ms
LEFT=${LEFT:-128}
VOCAB_SIZE=${VOCAB_SIZE:-250}
TAG=""
[ "$SOURCE" = huge ] && TAG=_huge
[ "$SOURCE" = adapt ] && TAG=_adapt
DATA=${DATA:-data$TAG}
EXP=${EXP:-zipformer/exp_kab${TAG}_bpe$VOCAB_SIZE}   # one folder per vocabulary
OUT=${OUT:-$HERE/android_model$TAG}
LANG_DIR=$DATA/lang_bpe_$VOCAB_SIZE

export PYTHONPATH=$ICEFALL:${PYTHONPATH:-}

setup() {
  mkdir -p "$WORK"
  # lhotse 2.x cannot checkpoint this recipe's sampler, so stay on 1.x
  pip install -q "lhotse<2" urllib3 datasets huggingface_hub soundfile lilcom sherpa-onnx sentencepiece
  if [ ! -d "$ICEFALL" ]; then
    git clone https://github.com/k2-fsa/icefall "$ICEFALL"
    git -C "$ICEFALL" checkout -q "$ICEFALL_COMMIT"
  fi
  # icefall's own requirements, minus its code-style tools
  grep -vE '^(black|isort|flake8|pycantonese)' "$ICEFALL/requirements.txt" > "$WORK/req.txt"
  pip install -q -r "$WORK/req.txt"
  patch_finetune
  python3 -c "
from huggingface_hub import hf_hub_download
hf_hub_download('$CKPT_REPO', 'exp/pretrained.pt', local_dir='$WORK/english')"
  echo "Setup done"
}

# The stock finetune.py reads GigaSpeech + LibriSpeech; make a Kabyle copy.
patch_finetune() {
  python3 - "$RECIPE/zipformer" <<'EOF'
import sys
from pathlib import Path

d = Path(sys.argv[1])
s = (d / "finetune.py").read_text()

def between(s, start, end, new):
    assert s.count(start) == 1 and s.count(end) == 1, "icefall changed: " + start
    i, j = s.index(start), s.index(end)
    assert i < j
    return s[:i] + new + s[j:]

s = between(s, "    gigaspeech_cuts = librispeech.gigaspeech_subset_small_cuts()\n",
            "    logging.info(train_cuts)\n", """\
    from lhotse import load_manifest_lazy

    train_cuts = load_manifest_lazy(args.manifest_dir / "kab_cuts_train.jsonl.gz")
""")
s = between(s, "    valid_cuts = librispeech.dev_clean_cuts()\n",
            "    if not params.print_diagnostics:\n        scan_pessimistic", """\
    kab_dev = load_manifest_lazy(args.manifest_dir / "kab_cuts_dev.jsonl.gz")
    valid_sets = ["kabyle-dev"]
    valid_dls = [librispeech.valid_dataloaders(kab_dev)]
    main_dev = args.manifest_dir / "kab_cuts_dev_main.jsonl.gz"
    if main_dev.is_file():  # second stage: also watch the first stage's dev set
        valid_sets.append("main-dev")
        valid_dls.append(librispeech.valid_dataloaders(load_manifest_lazy(main_dev)))

""")
old = '"warm_step": 2000,'
assert s.count(old) == 1, "icefall changed: " + old
s = s.replace(old, '"warm_step": int(__import__("os").environ.get("WARM_STEP", 2000)),')
out = d / "finetune_kabyle.py"
out.write_text(s)
out.chmod(0o755)
print("Wrote", out)
EOF
}

prepare() {
  cd "$RECIPE"
  local extra=()
  if [ "$SOURCE" = csv ]; then
    : "${TRAIN_CSV:?}" "${DEV_CSV:?}" "${TEST_CSV:?}" "${AUDIO_DIR:?}"
    extra+=(--train-csv "$TRAIN_CSV" --dev-csv "$DEV_CSV")
    extra+=(--test-csv "$TEST_CSV" --audio-dir "$AUDIO_DIR")
  fi
  [ -n "$CV_DIR" ] && extra+=(--cv-dir "$CV_DIR")
  python3 "$HERE/prepare_kabyle.py" --source "$SOURCE" --out-dir "$DATA" \
    --vocab-size "$VOCAB_SIZE" "${extra[@]}" "$@"
}

run_finetune() {
  cd "$RECIPE"
  python3 ./zipformer/finetune_kabyle.py \
    --world-size "$GPUS" \
    --num-epochs "$EPOCHS" \
    --exp-dir "$EXP" \
    --use-fp16 "$FP16" \
    --causal 1 \
    --bpe-model $LANG_DIR/bpe.model \
    --manifest-dir "$DATA/fbank" \
    --base-lr "$BASE_LR" \
    --lr-epochs 10 \
    --lr-batches 7500 \
    --enable-musan "$MUSAN" \
    --seed "$SEED" \
    --use-mux 0 \
    --num-workers 4 \
    --max-duration "$MAX_DURATION" \
    "$@"
}

# Kabyle has its own vocabulary, so only the acoustic layers (encoder_embed and
# encoder) come from English. The decoder and joiner start from scratch.
train() {
  run_finetune --start-epoch 1 --do-finetune 1 \
    --finetune-ckpt "$CKPT" --init-modules "encoder_embed,encoder"
}

resume() {
  run_finetune --start-epoch "${1:?usage: resume EPOCH}" --do-finetune 0
}

musan() {
  cd "$RECIPE"
  python3 "$HERE/prepare_musan.py" --musan-dir "${MUSAN_DIR:-$WORK/musan}" \
    --out-dir data_musan/fbank "$@"
}

adapt_prepare() {
  cd "$RECIPE"
  local base_lang=$FROM_DATA/lang_bpe_$VOCAB_SIZE f extra=()
  for f in "$base_lang/bpe.model" "$FROM_EXP/epoch-$FROM_EPOCH.pt" \
           "$FROM_EXP/epoch-$((FROM_EPOCH - FROM_AVG)).pt"; do
    [ -f "$f" ] || { echo "Missing: $RECIPE/$f"; exit 1; }
  done
  if [ "$TINY" = csv ]; then
    : "${TRAIN_CSV:?}" "${DEV_CSV:?}" "${TEST_CSV:?}" "${AUDIO_DIR:?}"
    extra+=(--train-csv "$TRAIN_CSV" --dev-csv "$DEV_CSV")
    extra+=(--test-csv "$TEST_CSV" --audio-dir "$AUDIO_DIR")
  fi
  python3 "$HERE/prepare_kabyle.py" --source "$TINY" --out-dir "$DATA" \
    --vocab-size "$VOCAB_SIZE" --reuse-lang "$base_lang" \
    --exclude-cuts "$FROM_DATA/fbank/kab_cuts_dev.jsonl.gz" "$FROM_DATA/fbank/kab_cuts_test.jsonl.gz" \
    --replay-cuts "$FROM_DATA/fbank/kab_cuts_train.jsonl.gz" --replay-hours "$REPLAY_HOURS" \
    "${extra[@]}" "$@"
  rm -f "$DATA/fbank/kab_cuts_dev_main.jsonl.gz"
  if [ "$TINY" = csv ]; then
    cp "$FROM_DATA/fbank/kab_cuts_dev.jsonl.gz" "$DATA/fbank/kab_cuts_dev_main.jsonl.gz"
  fi

  # The averaged model: all of it, encoder, decoder and joiner
  python3 ./zipformer/export.py --tokens "$base_lang/tokens.txt" --exp-dir "$FROM_EXP" \
    --epoch "$FROM_EPOCH" --avg "$FROM_AVG" --use-averaged-model 1 --causal 1 --jit 0
  mkdir -p "$EXP"
  mv "$FROM_EXP/pretrained.pt" "$EXP/init.pt"
  echo "$FROM_EXP epoch $FROM_EPOCH avg $FROM_AVG" > "$EXP/init.txt"
  echo "Ready. Starting model: $RECIPE/$EXP/init.pt"
}

# Everything needed to repeat a run, kept next to its checkpoints
record() {
  local r=$EXP/repro v
  mkdir -p "$r"
  cp "$HERE"/{run_kabyle.sh,prepare_kabyle.py,prepare_musan.py,evaluate_int8.py} \
    zipformer/finetune_kabyle.py "$r/"
  {
    date
    for v in TINY FROM_DATA FROM_EXP FROM_EPOCH FROM_AVG REPLAY_HOURS VOCAB_SIZE \
             EPOCHS BASE_LR WARM_STEP MUSAN SEED MAX_DURATION GPUS FP16; do
      echo "$v=${!v}"
    done
    echo "icefall=$(git -C "$ICEFALL" rev-parse HEAD)"
    echo "init=$(cat "$EXP/init.txt")"
    nvidia-smi -L || true
    python3 --version
  } > "$r/settings.txt"
  python3 -m pip freeze > "$r/pip_freeze.txt"
  sha256sum "$EXP/init.pt" $LANG_DIR/{bpe.model,tokens.txt} "$DATA"/fbank/*.jsonl.gz > "$r/sha256.txt"
}

adapt() {
  cd "$RECIPE"
  [ -f "$EXP/init.pt" ] || { echo "Run adapt-prepare first"; exit 1; }
  if [ -f "$EXP/epoch-1.pt" ]; then
    echo "$EXP already has a trained model. Set EXP=zipformer/another_name for a new try"
    echo "(on adapt-prepare, adapt and adapt-export), or use adapt-resume."
    exit 1
  fi
  if [ "$MUSAN" = 1 ]; then
    [ -f data_musan/fbank/musan_cuts.jsonl.gz ] || { echo "Run musan first"; exit 1; }
    cp data_musan/fbank/musan_cuts.jsonl.gz "$DATA/fbank/"
  fi
  patch_finetune
  record
  run_finetune --start-epoch 1 --do-finetune 1 --finetune-ckpt "$EXP/init.pt"
}

# Blend the weights of the starting model and the adapted one, and export that
adapt_mix() {
  local w=${1:?usage: adapt-mix SHARE_OF_ADAPTED_MODEL, e.g. 0.3}
  [[ $w =~ ^(0?\.[0-9]+|0|1|1\.0+|0\.[0-9]+)$ ]] || { echo "The share must be from 0 to 1"; exit 1; }
  cd "$RECIPE"
  local mix=$EXP/mix-$w out=${MIX_OUT:-$HERE/android_model_adapt_mix$w}
  local tag=epoch-99-avg-1-chunk-$CHUNK-left-$LEFT
  mkdir -p "$mix" "$out"
  python3 ./zipformer/export.py --tokens $LANG_DIR/tokens.txt --exp-dir "$EXP" \
    --epoch "$EPOCHS" --avg "$AVG" --use-averaged-model 1 --causal 1 --jit 0
  mv "$EXP/pretrained.pt" "$mix/adapted.pt"
  python3 - "$EXP/init.pt" "$mix/adapted.pt" "$w" "$mix/epoch-99.pt" <<'EOF'
import sys

import torch

old, new, w, out = sys.argv[1:]
old, new = (torch.load(x, map_location="cpu", weights_only=False)["model"] for x in (old, new))
w = float(w)
assert old.keys() == new.keys(), "the two models have different layers"
mixed = {}
for k, a in old.items():
    b = new[k]
    assert a.shape == b.shape, k
    if a.is_floating_point():
        mixed[k] = ((1 - w) * a.double() + w * b.double()).to(a.dtype)
    else:
        mixed[k] = a
torch.save({"model": mixed}, out)
print(f"Blended {len(mixed)} tensors: {w:g} adapted + {1 - w:g} starting model")
EOF
  rm "$mix/adapted.pt"
  echo "$w x $EXP epoch $EPOCHS avg $AVG + rest x init.pt ($(cat "$EXP/init.txt"))" | tee "$mix/mix.txt"
  python3 ./zipformer/export-onnx-streaming.py --tokens $LANG_DIR/tokens.txt \
    --exp-dir "$mix" --epoch 99 --avg 1 --use-averaged-model 0 \
    --causal 1 --chunk-size "$CHUNK" --left-context-frames "$LEFT"
  cp "$mix/encoder-$tag.int8.onnx" "$out/encoder.int8.onnx"
  cp "$mix/decoder-$tag.onnx" "$out/decoder.onnx"
  cp "$mix/joiner-$tag.int8.onnx" "$out/joiner.int8.onnx"
  cp $LANG_DIR/tokens.txt "$mix/mix.txt" "$out/"
  rm "$mix"/*.onnx
  echo "Exported to $out"
}

export_model() {
  cd "$RECIPE"
  python3 ./zipformer/export-onnx-streaming.py \
    --tokens $LANG_DIR/tokens.txt \
    --exp-dir "$EXP" \
    --epoch "$EPOCHS" --avg "$AVG" --use-averaged-model 1 \
    --causal 1 --chunk-size "$CHUNK" --left-context-frames "$LEFT"

  local out=$OUT
  local tag=epoch-$EPOCHS-avg-$AVG-chunk-$CHUNK-left-$LEFT
  mkdir -p "$out"
  cp "$EXP/encoder-$tag.int8.onnx" "$out/encoder.int8.onnx"
  cp "$EXP/decoder-$tag.onnx" "$out/decoder.onnx"   # tiny, so keep full precision
  cp "$EXP/joiner-$tag.int8.onnx" "$out/joiner.int8.onnx"
  cp $LANG_DIR/tokens.txt "$out/"
  ls -lh "$out"
}

evaluate() {
  python3 "$HERE/evaluate_int8.py" --model-dir "$OUT" \
    --cuts "$RECIPE/$DATA/fbank/kab_cuts_test.jsonl.gz" "$@"
}

cmd=${1:-help}
[ $# -gt 0 ] && shift
case $cmd in
  setup) setup ;;
  prepare) prepare "$@" ;;
  train) train ;;
  resume) resume "$@" ;;
  export) export_model ;;
  evaluate) cd "$RECIPE"; evaluate "$@" ;;
  musan) musan "$@" ;;
  adapt-prepare) adapt_prepare "$@" ;;
  adapt) adapt ;;
  adapt-resume) resume "$@" ;;
  adapt-export) export_model ;;
  adapt-mix) adapt_mix "$@" ;;
  adapt-evaluate) cd "$RECIPE"; evaluate "$@" ;;
  *) sed -n '2,33p' "$0" ;;
esac
