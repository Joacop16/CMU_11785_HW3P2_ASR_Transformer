"""
HW3P2 smoke test. Run from the handout directory, inside your `hw3` env:

    python smoke_test.py --root hw3_data_subset/hw3p2_data
    python smoke_test.py --root /path/to/full/hw3p2_data --epochs 25 --n-train 64

Stages (each prints PASS / WARN / FAIL):
  0. tests.test_decoding --mode greedy
  1. Data: batch shapes, SOS/EOS placement, transcript_lengths include <EOS>
  2. Model: param count, forward shapes, CTC input layout (T,B,V), log-probs
     normalised, CTC feasibility (T_enc vs target length, infinite losses)
  3. Overfit: CE and CTC fall on a tiny train subset, no NaN, no scheduler warning,
     attention keys contain dec_self / dec_cross
  4. Recognize: greedy decoding returns non-empty, non-degenerate text + CER/WER
  5. Gradient accumulation (remaining-gradients block) runs without error
  6. Full trainer.train() for 1 epoch: checkpoints, attention plots, text files saved

Use a GPU if you can: the trainer uses fp16 autocast + GradScaler.
"""
import os
import sys
import glob
import time
import argparse
import subprocess
import traceback
import warnings

os.environ.setdefault("WANDB_MODE", "disabled")  # keep the smoke test offline

import yaml
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

RESULTS = []


def report(status, name, detail=""):
    RESULTS.append((status, name, detail))
    print(f"[{status}] {name}" + (f" -- {detail}" if detail else ""))


def run_stage(title, fn, *a, **kw):
    print(f"\n=== {title} ===")
    try:
        return fn(*a, **kw)
    except Exception as e:  # keep going so later stages still report
        traceback.print_exc()
        report("FAIL", title, f"exception: {type(e).__name__}: {e}")
        return None


# ----------------------------------------------------------------------------
# Setup helpers
# ----------------------------------------------------------------------------
def make_loader(ds, n, bs, shuffle):
    """Small loader that keeps the dataset attributes the trainer reads."""
    n = min(n, len(ds))
    sub = Subset(ds, list(range(n)))
    sub.text_max_len = ds.text_max_len
    sub.feat_max_len = ds.feat_max_len
    sub.get_avg_chars_per_token = ds.get_avg_chars_per_token
    return DataLoader(sub, batch_size=bs, shuffle=shuffle, num_workers=0,
                      collate_fn=ds.collate_fn)


def build(args, device):
    from hw3lib.data import H3Tokenizer, ASRDataset
    from hw3lib.model import EncoderDecoderTransformer
    from hw3lib.trainers import ASRTrainer

    with open(args.config) as f:
        config = yaml.safe_load(f)

    config["data"]["root"] = args.root
    config["data"]["subset"] = 1.0
    config["data"]["batch_size"] = args.bs
    config["data"]["NUM_WORKERS"] = 0
    config["data"]["specaug"] = False
    config["training"]["use_wandb"] = False
    config["training"]["gradient_accumulation_steps"] = 1
    config["model"]["dropout"] = 0.0
    config["model"]["layer_drop_rate"] = 0.0

    tok = H3Tokenizer(token_map=config["tokenization"]["token_map"],
                      token_type=config["tokenization"]["token_type"])

    train_ds = ASRDataset(partition=config["data"]["train_partition"], config=config["data"],
                          tokenizer=tok, isTrainPartition=True, global_stats=None)
    stats = None
    if config["data"]["norm"] == "global_mvn":
        stats = (train_ds.global_mean, train_ds.global_std)
    val_ds = ASRDataset(partition=config["data"]["val_partition"], config=config["data"],
                        tokenizer=tok, isTrainPartition=False, global_stats=stats)
    test_ds = ASRDataset(partition=config["data"]["test_partition"], config=config["data"],
                         tokenizer=tok, isTrainPartition=False, global_stats=stats)

    max_feat = max(train_ds.feat_max_len, val_ds.feat_max_len, test_ds.feat_max_len)
    max_text = max(train_ds.text_max_len, val_ds.text_max_len, test_ds.text_max_len)
    max_len = max(max_feat, max_text)

    mc = config["model"].copy()
    mc.update({"input_dim": config["data"]["num_feats"], "max_len": max_len,
               "num_classes": tok.vocab_size})
    model = EncoderDecoderTransformer(**mc).to(device)

    trainer = ASRTrainer(model=model, tokenizer=tok, config=config, run_name="smoke_test",
                         config_file=args.config, device=device)
    return config, tok, train_ds, val_ds, model, trainer, max_text


# ----------------------------------------------------------------------------
# Stage 0: decoding unit test
# ----------------------------------------------------------------------------
def stage_decoding_test():
    r = subprocess.run([sys.executable, "-m", "tests.test_decoding", "--mode", "greedy"],
                       capture_output=True, text=True)
    tail = " | ".join((r.stdout + r.stderr).strip().splitlines()[-3:])
    if r.returncode == 0:
        report("PASS", "tests.test_decoding --mode greedy", tail)
    else:
        report("FAIL", "tests.test_decoding --mode greedy", tail)


# ----------------------------------------------------------------------------
# Stage 1: data checks
# ----------------------------------------------------------------------------
def stage_data(tok, loader):
    feats, shifted, golden, fl, tl = next(iter(loader))
    B = feats.size(0)
    print(f"feats {tuple(feats.shape)} shifted {tuple(shifted.shape)} golden {tuple(golden.shape)} "
          f"feat_lengths {fl.tolist()} transcript_lengths {tl.tolist()}")

    if shifted.shape == golden.shape and fl.numel() == B and tl.numel() == B:
        report("PASS", "batch shapes consistent")
    else:
        report("FAIL", "batch shapes consistent", "shifted/golden/lengths disagree")

    if (fl > feats.size(1)).any():
        report("FAIL", "feat_lengths <= padded length")
    else:
        report("PASS", "feat_lengths <= padded length")

    sos = getattr(tok, "sos_id", None)
    eos = getattr(tok, "eos_id", None)
    pad = getattr(tok, "pad_id", None)
    if sos is None or eos is None or pad is None:
        report("WARN", "tokenizer ids", f"missing attr: sos={sos} eos={eos} pad={pad}")
        return
    S = golden.size(1)
    bad_sos = [b for b in range(B) if shifted[b, 0].item() != sos]
    bad_eos = [b for b in range(B) if golden[b, tl[b] - 1].item() != eos]
    bad_pad = [b for b in range(B) if tl[b] < S and golden[b, tl[b]].item() != pad]
    bad_shift = [b for b in range(B)
                 if not torch.equal(shifted[b, 1:tl[b]], golden[b, :tl[b] - 1])]
    report("PASS" if not bad_sos else "FAIL", "shifted targets start with <SOS>", str(bad_sos[:5]))
    report("PASS" if not bad_eos else "FAIL",
           "transcript_lengths INCLUDE <EOS> (CTC off-by-one check)",
           f"rows where golden[len-1] != EOS: {bad_eos[:5]}")
    report("PASS" if not bad_pad else "FAIL", "golden padded with <PAD> after EOS", str(bad_pad[:5]))
    report("PASS" if not bad_shift else "FAIL", "shifted == [SOS] + golden[:-1]", str(bad_shift[:5]))


# ----------------------------------------------------------------------------
# Stage 2: model checks
# ----------------------------------------------------------------------------
def stage_model(tok, model, loader, device):
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    report("PASS" if n_params < 30_000_000 else "FAIL", "param count < 30M", f"{n_params:,}")

    feats, shifted, golden, fl, tl = next(iter(loader))
    B, S = shifted.shape
    V = tok.vocab_size
    model.eval()
    with torch.no_grad():
        seq_out, att, ctc = model(feats.to(device), shifted.to(device), fl.to(device), tl.to(device))

    ok = tuple(seq_out.shape) == (B, S, V)
    report("PASS" if ok else "FAIL", "decoder logits shape (B,S,V)", str(tuple(seq_out.shape)))
    report("PASS" if isinstance(att, dict) and any("dec_self" in k for k in att) and
           any("dec_cross" in k for k in att) else "WARN",
           "attention dict has dec_self / dec_cross keys", str(list(att.keys())[:6]) if isinstance(att, dict) else type(att))

    if not isinstance(ctc, dict) or "log_probs" not in ctc or "lengths" not in ctc:
        report("FAIL", "ctc_inputs has 'log_probs' and 'lengths'", f"got {type(ctc)} {list(ctc.keys()) if isinstance(ctc, dict) else ''}")
        return
    lp = ctc["log_probs"].float().cpu()
    lens = ctc["lengths"].cpu().long()
    print(f"ctc log_probs {tuple(lp.shape)}  lengths {lens.tolist()}")

    if lp.dim() != 3 or lp.shape[1] != B or lp.shape[2] != V:
        report("FAIL", "ctc log_probs layout is (T, B, V)",
               f"got {tuple(lp.shape)}; if it is (B,T,V) you need .transpose(0,1)")
        return
    report("PASS", "ctc log_probs layout is (T, B, V)")
    T = lp.shape[0]
    report("PASS" if lens.max() <= T else "FAIL", "ctc lengths <= T", f"max len {lens.max().item()} vs T {T}")

    err = torch.logsumexp(lp, -1).abs().max().item()
    report("PASS" if err < 1e-2 else "FAIL", "ctc log_probs are normalised (log_softmax)", f"max |logsumexp| = {err:.2e}")

    report("PASS" if (lens >= tl.cpu()).all() else "WARN",
           "ctc lengths >= transcript_lengths",
           f"enc frames {lens.tolist()} vs targets {tl.tolist()}")

    # zero_infinity=True in the trainer hides infeasible alignments, so look for them here
    per = F.ctc_loss(lp, golden.cpu(), lens, tl.cpu().long(), blank=tok.pad_id,
                     reduction="none", zero_infinity=False)
    n_inf = (~torch.isfinite(per)).sum().item()
    if n_inf == B:
        report("FAIL", "CTC loss finite without zero_infinity", f"{n_inf}/{B} infinite: time_reduction too high or lengths wrong")
    elif n_inf > 0:
        report("WARN", "CTC loss finite without zero_infinity", f"{n_inf}/{B} infinite samples (silently zeroed in training)")
    else:
        report("PASS", "CTC loss finite without zero_infinity", f"mean {per.mean().item():.2f}")


# ----------------------------------------------------------------------------
# Stage 3: overfit a tiny subset
# ----------------------------------------------------------------------------
def stage_overfit(trainer, model, loader, args, ctc_on):
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    trainer.optimizer = opt
    trainer.scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)

    hist, last_att = [], None
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        for ep in range(args.epochs):
            m, last_att = trainer._train_epoch(loader)
            hist.append(m)
            print(f"epoch {ep:02d}  ce={m['ce_loss']:.3f}  ctc={m['ctc_loss']:.3f}  joint={m['joint_loss']:.3f}")

    sched = [str(x.message) for x in w if "lr_scheduler.step()" in str(x.message)
             and "optimizer.step()" in str(x.message)]
    report("PASS" if not sched else "FAIL", "no 'lr_scheduler.step() before optimizer.step()' warning",
           sched[0][:90] if sched else "")

    finite = all(torch.isfinite(torch.tensor([m["ce_loss"], m["ctc_loss"], m["joint_loss"]])).all() for m in hist)
    report("PASS" if finite else "FAIL", "losses finite (no NaN/inf)")

    first, last = hist[0], hist[-1]
    report("PASS" if last["ce_loss"] < 0.9 * first["ce_loss"] else "FAIL",
           "CE loss falls", f"{first['ce_loss']:.3f} -> {last['ce_loss']:.3f}")
    if ctc_on:
        flat = abs(last["ctc_loss"] - first["ctc_loss"]) < 1e-6
        report("PASS" if (last["ctc_loss"] < 0.9 * first["ctc_loss"] and not flat) else "FAIL",
               "CTC loss falls (flat/0.0 => layout or length bug)",
               f"{first['ctc_loss']:.3f} -> {last['ctc_loss']:.3f}")

    keys = list(last_att.keys()) if isinstance(last_att, dict) else []
    ok = any("dec_self" in k for k in keys) and any("dec_cross" in k for k in keys)
    report("PASS" if ok else "WARN", "train attention has dec_self / dec_cross (needed for plots)", str(keys[:6]))


# ----------------------------------------------------------------------------
# Stage 4: greedy recognition
# ----------------------------------------------------------------------------
def stage_recognize(trainer, loader, max_text, n_expected):
    cfg = {"num_batches": None, "beam_width": 1, "temperature": 1.0, "repeat_penalty": 1.0}
    res = trainer.recognize(loader, cfg, config_name="smoke", max_length=max_text)

    report("PASS" if len(res) == n_expected else "FAIL", "one result per utterance", f"{len(res)} vs {n_expected}")
    gens = [r["generated"] for r in res]
    empty = sum(1 for g in gens if not g.strip())
    degenerate = sum(1 for g in gens if len(g.split()) > 5 and len(set(g.split())) <= 1)
    report("PASS" if empty < len(gens) else "FAIL", "generated text not all empty", f"{empty}/{len(gens)} empty")
    report("PASS" if degenerate == 0 else "WARN", "no repeated-single-word outputs", f"{degenerate}/{len(gens)}")

    if all("target" in r for r in res):
        met = trainer._calculate_asr_metrics([r["target"] for r in res], gens)
        report("PASS", "CER / WER computed", f"CER {met['cer']:.1f}%  WER {met['wer']:.1f}%")
    for r in res[:3]:
        print(f"  REF: {r.get('target', '')[:90]}\n  HYP: {r['generated'][:90]}\n")


# ----------------------------------------------------------------------------
# Stage 5: gradient accumulation with a remainder
# ----------------------------------------------------------------------------
def stage_accum(trainer, train_ds, args):
    loader = make_loader(train_ds, 7 * args.bs, args.bs, shuffle=True)  # 7 batches
    trainer.config["training"]["gradient_accumulation_steps"] = 3       # 7 % 3 != 0
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            m, _ = trainer._train_epoch(loader)
        sched = [x for x in w if "lr_scheduler.step()" in str(x.message) and "optimizer.step()" in str(x.message)]
        report("PASS" if not sched else "FAIL", "accumulation=3 with remainder block runs, no scheduler warning",
               f"ce={m['ce_loss']:.3f}")
    finally:
        trainer.config["training"]["gradient_accumulation_steps"] = 1


# ----------------------------------------------------------------------------
# Stage 6: real trainer.train() for 1 epoch
# ----------------------------------------------------------------------------
def stage_train(trainer, small_train, small_val):
    t0 = time.time()
    trainer.train(small_train, small_val, epochs=1)
    files = [p for p in glob.glob("expts/**/*", recursive=True)
             if os.path.isfile(p) and os.path.getmtime(p) >= t0 - 1]
    ckpt_last = [p for p in files if "checkpoint-last-epoch-model" in p]
    ckpt_best = [p for p in files if "checkpoint-best-metric-model" in p]
    attn = [p for p in files if f"{os.sep}attn{os.sep}" in p or "/attn/" in p]
    text = [p for p in files if f"{os.sep}text{os.sep}" in p or "/text/" in p]
    report("PASS" if ckpt_last else "FAIL", "last-epoch checkpoint saved", ckpt_last[0] if ckpt_last else "")
    report("PASS" if ckpt_best else "FAIL", "best-metric checkpoint saved", ckpt_best[0] if ckpt_best else "")
    report("PASS" if attn else "WARN", "attention plots saved (expts/<run>/attn)", f"{len(attn)} file(s)")
    report("PASS" if text else "WARN", "generated text saved (expts/<run>/text)", f"{len(text)} file(s)")


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="hw3_data_subset/hw3p2_data")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--epochs", type=int, default=15, help="overfit epochs")
    ap.add_argument("--n-train", type=int, default=32, help="utterances in the overfit subset")
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--skip-decoding-test", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")
    if device == "cpu":
        print("NOTE: trainer uses fp16 autocast + GradScaler; this may fail or be very slow on CPU. Prefer a GPU.")
    torch.manual_seed(0)

    if not args.skip_decoding_test:
        run_stage("Stage 0: greedy decoding unit test", stage_decoding_test)

    built = run_stage("Build datasets / model / trainer", build, args, device)
    if built is None:
        return finish()
    config, tok, train_ds, val_ds, model, trainer, max_text = built
    ctc_on = trainer.ctc_weight > 0

    small_train = make_loader(train_ds, args.n_train, args.bs, shuffle=True)
    eval_train = make_loader(train_ds, args.n_train, args.bs, shuffle=False)
    small_val = make_loader(val_ds, 2 * args.bs, args.bs, shuffle=False)

    run_stage("Stage 1: data", stage_data, tok, make_loader(train_ds, args.bs, args.bs, False))
    run_stage("Stage 2: model", stage_model, tok, model, make_loader(train_ds, args.bs, args.bs, False), device)
    run_stage("Stage 3: overfit tiny subset", stage_overfit, trainer, model, small_train, args, ctc_on)
    run_stage("Stage 4: greedy recognition (train subset)", stage_recognize, trainer, eval_train,
              max_text, len(eval_train.dataset))
    run_stage("Stage 4b: greedy recognition (val subset)", stage_recognize, trainer, small_val,
              max_text, len(small_val.dataset))
    run_stage("Stage 5: gradient accumulation remainder", stage_accum, trainer, train_ds, args)
    run_stage("Stage 6: trainer.train() 1 epoch", stage_train, trainer, small_train, small_val)
    finish()


def finish():
    print("\n================ SUMMARY ================")
    for status, name, detail in RESULTS:
        print(f"[{status}] {name}" + (f" -- {detail}" if detail else ""))
    n_fail = sum(1 for s, _, _ in RESULTS if s == "FAIL")
    n_warn = sum(1 for s, _, _ in RESULTS if s == "WARN")
    print(f"\n{len(RESULTS)} checks: {n_fail} FAIL, {n_warn} WARN")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
