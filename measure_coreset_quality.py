
import argparse
import csv
import importlib
import math
import os
from collections import defaultdict
from pathlib import Path
import zlib

import numpy as np

RATIOS = ["0.001", "0.002", "0.003", "0.005", "0.01", "0.02", "0.03", "0.05", "0.1"]
Q = 20
KEY = ["method", "training_percent", "ratio", "rep", "category"]
METRICS = ["covering_radius", "dispersion", "facility_location", "cluster_coverage"]
FIELDS = KEY + [
    "seed", "gallery_path", "index_path", "n_gallery", "n_coreset", "dimension",
    "target_size", "exact_match_fraction", "max_member_l2_error",
] + METRICS + [
    "robustness", "robustness_clean_radius", "noisy_radius", "noise_std",
    "noise_seed", "robustness_protocol", "sampler_name",
]
SUMMARY_FIELDS = [
    "method", "training_percent", "ratio", "n_categories", "runs_min",
    "runs_max", "balanced", "complete_expected", "n_robustness",
    "robustness_protocol", "noise_std",
] + METRICS + ["run_to_run_stability", "robustness"]


def faiss_module():
    import faiss
    return faiss


def matrix(x, name):
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    x = np.ascontiguousarray(x, dtype=np.float32)
    if x.ndim != 2 or not x.shape[0] or not x.shape[1]:
        raise ValueError(f"{name}: expected a nonempty 2-D feature array, got {x.shape}")
    for start in range(0, len(x), 4096):
        if not np.isfinite(x[start:start + 4096]).all():
            raise ValueError(f"{name}: non-finite features")
    return x


def unit_rows(x, dtype=np.float32):
    v = np.asarray(x, dtype=dtype)
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Cosine similarity is undefined for zero-norm features.")
    return np.ascontiguousarray(v / norms)


def dispersion(c):
    if len(c) < 2:
        raise ValueError("Dispersion requires at least two coreset entries.")
    u = unit_rows(c, np.float64)
    s = u.sum(axis=0, dtype=np.float64)
    k = len(c)
    mean_cosine = (np.dot(s, s) - np.sum(u * u, dtype=np.float64)) / (k * (k - 1))
    return float(1 - np.clip(mean_cosine, -1.0, 1.0))


def flat_index(v, metric):
    f = faiss_module()
    idx = f.IndexFlatL2(v.shape[1]) if metric == "l2" else f.IndexFlatIP(v.shape[1])
    idx.add(v)
    return idx


def radius(g, c, batch_size, idx=None):
    idx = flat_index(c, "l2") if idx is None else idx
    max_d2 = 0.0
    for start in range(0, len(g), batch_size):
        d2, _ = idx.search(g[start:start + batch_size], 1)
        if not np.isfinite(d2).all():
            raise ValueError("Nonfinite FAISS L2 distances.")
        max_d2 = max(max_d2, float(d2.max()))
    return math.sqrt(max_d2)  # FAISS IndexFlatL2 returns squared Euclidean distances.


def facility_location(g, c, batch_size):
    idx = flat_index(unit_rows(c), "ip")
    total = 0.0
    for start in range(0, len(g), batch_size):
        q = unit_rows(g[start:start + batch_size])
        sims, _ = idx.search(q, 1)
        total += float(np.clip(sims, -1, 1).sum(dtype=np.float64))
    return total / len(g)


def read_bank(path):
    f = faiss_module()
    idx = f.read_index(str(path))
    if type(idx).__name__ != "IndexFlatL2":
        raise TypeError(f"Expected IndexFlatL2, got {type(idx).__name__}: {path}")
    if idx.ntotal == 0:
        raise ValueError(f"Empty FAISS bank: {path}")
    return idx, matrix(idx.reconstruct_n(0, idx.ntotal), "C")


class Gallery:
    def __init__(self, path, batch_size, membership_tol):
        from sklearn.cluster import MiniBatchKMeans
        self.path = Path(path)
        # float32, original, non-normalized embeddings.
        self.g = matrix(np.load(self.path, allow_pickle=False), "G")
        if len(self.g) < Q:
            raise ValueError(f"Cluster coverage needs at least {Q} gallery points.")
        self.batch_size = batch_size
        self.membership_tol = membership_tol
        self.kmeans = MiniBatchKMeans(
            n_clusters=Q, random_state=42, n_init=3, batch_size=1024
        )
        self.kmeans.fit(self.g)
        self.labels = self.kmeans.labels_
        self.gallery_index = None

    def membership(self, c):
        # Exact byte matches first; there are usually far fewer C than G rows.
        pending = defaultdict(list)
        for j, row in enumerate(c):
            pending[row.tobytes()].append(j)
        positions = np.full(len(c), -1, dtype=np.int64)
        for i, row in enumerate(self.g):
            matched = pending.pop(row.tobytes(), None)
            if matched is not None:
                positions[matched] = i
            if not pending:
                break
        missing = np.flatnonzero(positions < 0)
        exact_fraction = 1.0 - len(missing) / len(c)
        max_err = 0.0
        if len(missing):
            if self.membership_tol <= 0:
                raise ValueError(f"{len(missing)} stored C rows do not exactly match G.")
            if self.gallery_index is None:
                self.gallery_index = flat_index(self.g, "l2")
            for start in range(0, len(missing), self.batch_size):
                ids = missing[start:start + self.batch_size]
                _, nearest = self.gallery_index.search(c[ids], 1)
                nearest = nearest[:, 0]
                if np.any(nearest < 0):
                    raise ValueError("Cannot match a stored coreset vector to G.")
                # Direct difference avoids cancellation in near-zero FAISS distances.
                err = np.linalg.norm(
                    c[ids].astype(np.float64) - self.g[nearest].astype(np.float64), axis=1
                )
                max_err = max(max_err, float(err.max()))
                positions[ids] = nearest
            if max_err > self.membership_tol:
                raise ValueError(
                    f"C and G mismatch: exact_fraction={exact_fraction:.6f}, "
                    f"max L2 match error={max_err:.6g} > {self.membership_tol}. "
                    "Check original subset, seed, preprocessing, model and method."
                )
            print(f"WARNING: tolerance matched {len(missing)} rows; max error={max_err:.6g}")
        return positions, exact_fraction, max_err


def robust_metrics(g, saved_radius, args, category, ratio):
    # Reuse the sampler callback from the user's existing gallery-only script.
    # This is optional and does not instantiate the backbone or test model.
    import torch
    import patchcore.utils
    device = torch.device(args.sampler_device)
    mod = importlib.import_module(args.sampler_module)
    cmd = mod.sampler
    callback = getattr(cmd, "callback", cmd)
    _, factory = callback(args.sampler_name, float(ratio))

    def select(data):
        patchcore.utils.fix_seeds(args.seed, device)
        sampler = factory(device)
        if sampler is None:
            raise ValueError(f"Unknown sampler name: {args.sampler_name}")
        result = matrix(sampler.run(data.copy()), "reconstructed C")
        if result.shape[1] != data.shape[1]:
            raise ValueError("Sampler did not return original-dimensional vectors.")
        budget = max(1, int(len(data) * float(ratio)))
        if not 1 <= len(result) <= budget:
            raise ValueError(f"Reconstructed bank size {len(result)} exceeds budget {budget}.")
        return result

    # Deterministic noise shared by methods/ratios for the same category and rep,
    # independent of sampler RNG. The original paper specifies absolute sigma=.01.
    noise_seed = int(np.random.SeedSequence([
        args.seed, args.rep, zlib.crc32(category.encode("utf-8"))
    ]).generate_state(1)[0])
    rng = np.random.default_rng(noise_seed)
    noisy = g.copy()
    for start in range(0, len(noisy), args.batch_size):
        block = noisy[start:start + args.batch_size]
        block += (rng.standard_normal(block.shape).astype(np.float32) * args.noise_std)

    if args.paired_clean:
        clean_c = select(g)
        clean_r = radius(g, clean_c, args.batch_size)
        del clean_c
        protocol = "paired_clean_reselection"
    else:
        clean_r = saved_radius
        protocol = "saved_clean_bank"

    noisy_c = select(noisy)
    noisy_r = radius(noisy, noisy_c, args.batch_size)
    # Eq. 22: absolute relative change, not a percent; no artificial clipping.
    rob = None if clean_r == 0 else 1 - abs(noisy_r - clean_r) / clean_r
    return {
        "robustness": rob, "robustness_clean_radius": clean_r,
        "noisy_radius": noisy_r, "noise_std": args.noise_std,
        "noise_seed": noise_seed, "robustness_protocol": protocol,
        "sampler_name": args.sampler_name,
    }


def measure_one(gallery, bank_path, category, ratio, args):
    idx, c = read_bank(bank_path)
    g = gallery.g
    if c.shape[1] != g.shape[1]:
        raise ValueError(f"Dimension mismatch: G={g.shape}, C={c.shape}")
    k = max(1, int(len(g) * float(ratio)))
    if len(c) > k:
        raise ValueError(f"Stored C={len(c)} exceeds target K={k}. Check path/ratio.")
    if args.method.lower() == "leverage" and len(c) != k:
        raise ValueError(f"Leverage expected C={k}, found {len(c)}. Check subset/ratio.")
    pos, exact_fraction, max_err = gallery.membership(c)
    r = radius(g, c, args.batch_size, idx=idx)
    result = {
        "method": args.method, "training_percent": args.p, "ratio": float(ratio),
        "rep": args.rep, "category": category, "seed": args.seed,
        "gallery_path": str(gallery.path.resolve()), "index_path": str(Path(bank_path).resolve()),
        "n_gallery": len(g), "n_coreset": len(c), "dimension": g.shape[1],
        "target_size": k, "exact_match_fraction": exact_fraction,
        "max_member_l2_error": max_err,
        "covering_radius": r, "dispersion": dispersion(c),
        "facility_location": facility_location(g, c, args.batch_size),
        "cluster_coverage": len(np.unique(gallery.labels[pos])) / Q,
    }
    # Default leaves robustness blank rather than inventing a value.
    if args.robustness:
        result.update(robust_metrics(g, r, args, category, ratio))
    print(
        f"{category} r={ratio}: "
        + " | ".join(f"{m}={result[m]:.6f}" for m in METRICS)
        + (f" | robustness={result['robustness']}" if args.robustness else "")
    )
    return result


def write_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write atomically, so progress survives interruption.
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="raise")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def load_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def row_key(r):
    return (r["method"], int(r["training_percent"]), float(r["ratio"]),
            int(r["rep"]), r["category"])


def upsert(path, row):
    path = Path(path)
    rows = load_csv(path) if path.exists() else []
    # One row per method/p/r/rep/category, not duplicate measurements.
    key = row_key(row)
    rows = [r for r in rows if row_key(r) != key]
    rows.append(row)
    write_csv(path, rows, FIELDS)
    print(f"Saved {path}")


def usable(x):
    return x not in ("", None) and math.isfinite(float(x))


def summarize(args):
    groups = defaultdict(lambda: defaultdict(dict))
    for row in load_csv(args.input):
        method, p, ratio, rep, cat = row_key(row)
        if rep in groups[(method, p, ratio)][cat]:
            raise ValueError(f"Duplicate row: {method}, {p}, {ratio}, {rep}, {cat}")
        groups[(method, p, ratio)][cat][rep] = row
    if not groups:
        raise ValueError("No measurements in CSV.")
    summaries = []
    for (method, p, ratio), cats in sorted(groups.items()):
        counts = [len(v) for v in cats.values()]
        rep_sets = [set(v) for v in cats.values()]
        balanced = all(x == rep_sets[0] for x in rep_sets)
        complete = (balanced and len(cats) == args.expected_categories
                    and min(counts) == max(counts) == args.expected_reps)
        rows = [row for v in cats.values() for row in v.values()]
        rob_rows = [r for r in rows if usable(r.get("robustness"))]
        protocols = {r["robustness_protocol"] for r in rob_rows}
        noise_stds = {float(r["noise_std"]) for r in rob_rows}
        result = {
            "method": method, "training_percent": p, "ratio": ratio,
            "n_categories": len(cats), "runs_min": min(counts), "runs_max": max(counts),
            "balanced": balanced, "complete_expected": complete,
            "n_robustness": len(rob_rows),
            "robustness_protocol": ";".join(sorted(protocols)),
            "noise_std": ";".join(str(s) for s in sorted(noise_stds)),
        }

        def macro_mean(metric):
            # Per-category run mean, then equal-weight mean over categories.
            if not all(usable(r.get(metric)) for r in rows):
                return None
            return float(np.mean([
                np.mean([float(r[metric]) for r in v.values()])
                for v in cats.values()
            ]))

        for m in METRICS:
            result[m] = macro_mean(m)

        # Eq. 21 uses population SD across runs within category, then category mean.
        result["run_to_run_stability"] = (
            float(np.mean([
                np.std([float(r["covering_radius"]) for r in v.values()], ddof=0)
                for v in cats.values()
            ])) if balanced and min(counts) >= 2 else None
        )
        result["robustness"] = (
            macro_mean("robustness") if len(protocols) == 1 and len(noise_stds) == 1
            else None
        )
        if not complete:
            print(f"WARNING: incomplete {method} p={p} r={ratio}: "
                  f"{len(cats)} categories, {min(counts)}..{max(counts)} runs.")
        summaries.append(result)
    write_csv(args.out, summaries, SUMMARY_FIELDS)
    print("Saved aggregate CSV:", args.out)


def shared(p):
    p.add_argument("--method", default="Leverage")
    p.add_argument("--p", type=int, required=True, choices=[10, 20, 50, 100])
    p.add_argument("--rep", type=int, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="quality_runs.csv")
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--faiss-threads", type=int, default=0,
                   help="0 leaves the installed FAISS default unchanged.")
    p.add_argument("--membership-tol", type=float, default=0.001,
                   help="Maximum direct L2 reconstruction match error. 0 requires byte equality.")
    p.add_argument("--robustness", action="store_true")
    p.add_argument("--paired-clean", action="store_true",
                   help="Re-select clean and noisy banks with identical sampler seeds for robustness.")
    p.add_argument("--noise-std", type=float, default=0.01)
    p.add_argument("--sampler-module", default="run_patchcore_coreset_quality")
    p.add_argument("--sampler-name", default=None,
                   help="Original CLI sampler name; defaults to leverage only for Leverage.")
    p.add_argument("--sampler-device", default="cuda")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    one = sub.add_parser("measure", help="One saved bank and matching gallery.")
    shared(one)
    one.add_argument("--gallery", required=True)
    one.add_argument("--index", required=True)
    one.add_argument("--category", required=True)
    one.add_argument("--ratio", required=True, type=float)
    batch = sub.add_parser("batch", help="All ratios/categories for one p/rep/method.")
    shared(batch)
    batch.add_argument("--gallery-root", required=True,
                       help="Directory containing mvtec_bottle/full_train_features.npy etc.")
    batch.add_argument("--index-pattern", required=True,
                       help="Path template containing {ratio} and {category}; also {p} and {rep}.")
    batch.add_argument("--ratios", nargs="+", default=RATIOS)
    batch.add_argument("--categories", nargs="+", default=None,
                       help="Names like mvtec_bottle; default all saved galleries.")
    summ = sub.add_parser("summarize", help="Aggregate CSV across categories and repetitions.")
    summ.add_argument("--input", default="quality_runs.csv")
    summ.add_argument("--out", default="quality_summary.csv")
    summ.add_argument("--expected-categories", type=int, default=15)
    summ.add_argument("--expected-reps", type=int, default=10)
    args = parser.parse_args()
    if args.action == "summarize":
        summarize(args)
        return
    if (args.batch_size < 1 or args.rep < 1 or args.seed < 0
            or args.membership_tol < 0 or args.noise_std < 0):
        parser.error("Invalid batch size, seed, repetition, or tolerance.")
    if args.paired_clean and not args.robustness:
        parser.error("--paired-clean requires --robustness.")
    if args.robustness and args.sampler_name is None:
        if args.method.lower() != "leverage":
            parser.error("Specify the original --sampler-name for non-Leverage robustness.")
        args.sampler_name = "leverage"
    if args.robustness and args.method.lower() == "leverage" and args.sampler_name != "leverage":
        parser.error("For Leverage robustness, use --sampler-name leverage.")
    if args.robustness and args.sampler_name == "identity":
        parser.error("Identity is only for feature extraction, not reduced-bank robustness.")
    if args.faiss_threads > 0:
        faiss_module().omp_set_num_threads(args.faiss_threads)
    if args.action == "measure":
        if not 0 < args.ratio <= 1:
            parser.error("Ratio must lie in (0, 1].")
        gallery = Gallery(args.gallery, args.batch_size, args.membership_tol)
        upsert(args.out, measure_one(gallery, args.index, args.category, args.ratio, args))
    else:
        root = Path(args.gallery_root)
        if "{ratio}" not in args.index_pattern or "{category}" not in args.index_pattern:
            parser.error("--index-pattern must include {ratio} and {category}.")
        categories = args.categories or sorted(
            p.parent.name for p in root.glob("*/full_train_features.npy")
        )
        if not categories:
            raise FileNotFoundError(f"No gallery files found under {root}")
        for category in categories:
            gallery_path = root / category / "full_train_features.npy"
            gallery = Gallery(gallery_path, args.batch_size, args.membership_tol)
            for ratio in args.ratios:
                if not 0 < float(ratio) <= 1:
                    parser.error(f"Invalid ratio: {ratio}")
                bank_path = args.index_pattern.format(ratio=ratio, category=category,
                                                       p=args.p, rep=args.rep)
                upsert(args.out, measure_one(gallery, bank_path, category, ratio, args))
            del gallery


if __name__ == "__main__":
    main()
