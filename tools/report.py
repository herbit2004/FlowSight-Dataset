#!/usr/bin/env python3
"""Summarize the March 2026 FlowSight release offline using only the Python standard library."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median


GROUPS = ("real", "meaningful", "chaos", "misleading")
TYPES = ("factual", "reasoning", "negation")
LEVELS = ("easy", "medium", "hard")
MARCH_SHA256 = "b88b8a26868e0dac18d8ee756b0ebeda75e953bb8674e8b3e5be5f5f5bc83ba0"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def score(bits):
    """Percent correct and nominal 95% Wilson interval at the answer level."""
    n, k, z = len(bits), sum(bits), 1.96
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    margin = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / den
    return dict(correct=k, n=n, pct=100 * p, lo=100 * (center - margin), hi=100 * (center + margin))


def contrasts(cells):
    """Original two-proportion comparisons under a working-independence assumption."""
    pairs = [("meaningful", "misleading"), ("chaos", "real"), ("factual", "reasoning"),
             ("reasoning", "negation"), ("easy", "medium"), ("medium", "hard")]
    result = {}
    for a, b in pairs:
        x, y = cells[a], cells[b]
        p = (x["correct"] + y["correct"]) / (x["n"] + y["n"])
        se = math.sqrt(p * (1 - p) * (1 / x["n"] + 1 / y["n"]))
        delta = x["pct"] - y["pct"]
        z = delta / 100 / se
        result[a + "/" + b] = dict(points=delta, z=z, p=math.erfc(abs(z) / math.sqrt(2)))
    return result


def release_info(folder):
    records, lengths, repositories = {}, defaultdict(list), Counter()
    for filename in ("metadata.json", "synthetic_metadata.json"):
        for row in read(folder / filename):
            sid = str(row["id"]).zfill(3)
            if "repo" in row:
                repositories[row["repo"]] += 1
                group = "real"
            else:
                group = row.get("nonsense_subtype", "meaningful")
            require(group in GROUPS and sid not in records, "Unexpected record " + sid)
            items = read(folder / sid / "qa.json")
            require(len(items) == 6 and all(len(q["options"]) == 4 and 0 <= q["correct_index"] < 4
                                           for q in items), "Unexpected question format " + sid)
            records[sid] = (group, items)
            lengths[group].append(row["mermaid_lines"])
    release = {g: len(lengths[g]) for g in GROUPS}
    require(list(release.values()) == [500, 200, 150, 150], "Unexpected release counts.")
    lines = {g: dict(mean=mean(lengths[g]), median=median(lengths[g])) for g in GROUPS}
    return records, dict(release=release, source_lines=lines, repositories=len(repositories))


def pilot_scores(root):
    """Read the two matched pilots separately. No pilot answers enter the main scores."""
    summaries = {}
    first = None
    for version in ("pilot_v3", "pilot_v4"):
        data = read(root / "pilots" / version / "out" / "eval_results.json")
        keys, scores = {}, defaultdict(list)
        for row in data["results"]:
            key = (row["model"], row["sample"], row["qidx"])
            keys[key] = (row["data_type"], row["correct_letter"])
            value = int(row["predicted"] == row["correct_letter"])
            require(value == row["correct"], "Unexpected pilot score.")
            scores[row["data_type"]].append(value)
            scores["all"].append(value)
        require(len(keys) == len(scores["all"]) == 1440, "Unexpected pilot dimensions.")
        if first is not None:
            require(first == keys, "Mismatched pilot questions.")
        first = keys
        summaries[version] = {g: score(scores[g]) for g in GROUPS + ("all",)}
    return summaries


def collect(root):
    folder = root / "benchmark_run"
    raw = (folder / "state.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == MARCH_SHA256,
            "Expected the archived March 2026 run. Check benchmark_run/state.json against 77dbcb8.")
    state = json.loads(raw)
    manifest = read(folder / "selection_manifest.json")
    require(manifest == list(state["samples"].values()), "Manifest differs from the archived run.")
    ids = [t["sample_id"] for t in manifest]
    models = state["models"]
    require((len(set(ids)), len(models), len(state["tasks"])) == (500, 11, 5500),
            "Unexpected run dimensions.")
    records, data = release_info(root / "dataset")
    values, usage, lengths = defaultdict(list), defaultdict(list), defaultdict(list)
    counts, tags = Counter(), {g: Counter() for g in GROUPS}
    for row in manifest:
        sid, group = row["sample_id"], row["data_type"]
        source, items = records[sid]
        require(group == source, "Group mismatch for " + sid)
        counts[group] += 1
        for item in items:
            for tag in (item["type"], item["difficulty"]):
                counts[tag] += 1
                tags[group][tag] += 1
        for model in models:
            task = state["tasks"][model + "::" + sid]
            require(task["status"] == "done" and task["total"] == len(task["per_question"])
                    == len(task["answers"]) == 6, "Incomplete record " + sid)
            hits = 0
            for i, (rec, q) in enumerate(zip(task["per_question"], items)):
                ty, lv = q["type"], q["difficulty"]
                key = "ABCD"[q["correct_index"]]
                answer = task["answers"][i]
                correct = int(answer == key)
                require((rec["idx"], rec["type"], rec["difficulty"], rec["correct_answer"],
                         rec["answer"], rec["is_correct"]) == (i, ty, lv, key, answer, correct),
                        "Mismatched question in " + sid)
                hits += correct
                for cell in ("all", group, ty, lv, group + "/" + ty, group + "/" + lv):
                    values[cell].append(correct)
                for cell in ("all", group, ty, lv):
                    values[model + "|" + cell].append(correct)
            require(hits == task["correct"], "Mismatched total for " + sid)
            if model.endswith("-thinking"):
                tokens = task["usage"]["reasoning_tokens"]
                require(tokens > 0, "Missing token usage for " + sid)
                usage[model].append((tokens, hits))
                lengths[group].append((tokens, hits))
    quintiles = {}
    for model, rows in usage.items():
        rows.sort(key=lambda pair: pair[0])  # stable ties in manifest order
        require(len(rows) == 500, "Unexpected response count for " + model)
        quintiles[model] = [sum(h for _, h in rows[i:i + 100]) * 100 / 600 for i in range(0, 500, 100)]
    thinking = {g: dict(tokens=mean(x for x, _ in lengths[g]),
                        pct=mean(h for _, h in lengths[g]) * 100 / 6) for g in GROUPS}
    cells = {k: score(v) for k, v in values.items()}
    data.update(sample={k: counts[k] for k in GROUPS + TYPES + LEVELS}, tags=tags, models=models,
                scores=cells, quintiles=quintiles, thinking=thinking,
                comparisons=contrasts(cells), pilots=pilot_scores(root))
    return data


def report(data):
    cells = data["scores"]
    print("Released diagrams:", data["release"])
    print("Source repositories:", data["repositories"])
    print("Evaluated diagrams by group and questions by tag:", data["sample"])
    print("Overall: {correct}/{n} = {pct:.2f}%".format(**cells["all"]))

    def header(title, keys):
        print(f"{title:37}", " ".join(f"{k:>11}" for k in keys))

    def row(name, scores):
        print(f"{name:37}", " ".join(f"{value:11.2f}" for value in scores))

    print("\nMean and median number of Mermaid source lines in the release")
    for g in GROUPS:
        row(g, (data["source_lines"][g][k] for k in ("mean", "median")))
    print("\nEvaluated question counts by group")
    header("Group", TYPES + LEVELS)
    for g in GROUPS:
        print(f"{g:37}", " ".join(f"{data['tags'][g][k]:11d}" for k in TYPES + LEVELS))
    print("\nAccuracy against released keys (%)")
    for cols in (GROUPS + ("all",), TYPES + LEVELS):
        header("Endpoint", cols)
        for model in data["models"]:
            row(model, (cells[model + "|" + k]["pct"] for k in cols))
        row("Pooled", (cells[k]["pct"] for k in cols))
    header("Group", TYPES + LEVELS)
    for g in GROUPS:
        row(g, (cells[g + "/" + k]["pct"] for k in TYPES + LEVELS))
    print("\nNominal Wilson intervals (%)")
    for k in list(GROUPS + TYPES + LEVELS) + [m + "|all" for m in data["models"]]:
        print(f"{k:42}", "{pct:6.2f}  [{lo:5.2f}, {hi:5.2f}]".format(**cells[k]))
    print("\nDescriptive comparisons (percentage points, nominal z, nominal two-sided p)")
    for k, v in data["comparisons"].items():
        print(f"{k:37}", "{points:9.2f} {z:8.2f} {p:10.3g}".format(**v))
    print("\nThinking models: shortest to longest reasoning-token quintile (%)")
    for model, rates in data["quintiles"].items():
        row(model, rates)
    print("\nThinking models: mean reasoning tokens per response and accuracy (%)")
    for g, v in data["thinking"].items():
        row(g, [v["tokens"], v["pct"]])
    print("\nProtocol pilots (%) on a separate 40-diagram set, excluded from all scores above")
    header("Protocol", GROUPS + ("all",))
    for name, scores in data["pilots"].items():
        row(name, (scores[g]["pct"] for g in GROUPS + ("all",)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="FlowSight-Dataset checkout (default: parent of tools/)")
    parser.add_argument("--json", action="store_true", help="Print unrounded results as JSON")
    args = parser.parse_args()
    result = collect(args.root)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        report(result)
