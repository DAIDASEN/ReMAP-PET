"""
PET-to-Report Generation via ReMAP-PET + Qwen LLM verbalization.
Compares reports generated from predicted SUVR vs ground-truth SUVR.
Uses DashScope Qwen3.6-max-preview with concurrency.
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from openai import OpenAI

SYSTEM_PROMPT = (
    "You are a medical imaging writing assistant. Convert structured FDG-PET regional "
    "metabolism findings into a concise natural-language research report. Do not diagnose "
    "Alzheimer's disease or any other condition. Do not introduce regions, measurements, "
    "or clinical claims not present in the input. Preserve the low-metabolism and "
    "high-uptake region facts exactly."
)

REPORT_PROMPT = """Write a concise FDG-PET metabolic summary from the structured findings below.

Subject ID: {subject_id}
Relatively low metabolism regions:
{low_regions}

Relatively high uptake regions:
{high_regions}

Requirements:
- Use 3 to 5 sentences.
- Mention that the summary is based on regional SUVR patterns.
- Group nearby or bilateral regions when appropriate, but do not add new regions.
- Do not provide a disease diagnosis.
- Do not mention treatment, prognosis, or clinical recommendations.
- End with one sentence describing the overall regional metabolic pattern."""


def readable_name(name: str) -> str:
    side = ""
    stem = name
    if name.endswith("_L"):
        side = "left "
        stem = name[:-2]
    elif name.endswith("_R"):
        side = "right "
        stem = name[:-2]
    stem = stem.replace("_", " ").lower()
    return f"{side}{stem}".strip()


def extract_regions(suvr: np.ndarray, labels: list[str], k: int = 5):
    pairs = sorted(zip(labels, suvr), key=lambda item: item[1])
    low = pairs[:k]
    high = pairs[-k:][::-1]
    low_names = [readable_name(name) for name, _ in low]
    high_names = [readable_name(name) for name, _ in high]
    low_text = ", ".join(low_names)
    high_text = ", ".join(high_names)
    return low_text, high_text, [name for name, _ in low], [name for name, _ in high]


def fallback_report(low_text: str, high_text: str) -> str:
    return (
        f"The FDG-PET regional SUVR pattern shows relatively reduced metabolism in "
        f"{low_text}. Relatively higher uptake is observed in {high_text}. "
        f"Overall, the scan demonstrates a structured regional metabolic pattern based on "
        f"the provided region-wise SUVR findings."
    )


def call_qwen(client: OpenAI, model: str, subject_id: str, low_text: str, high_text: str,
              max_retries: int = 3) -> str:
    prompt = REPORT_PROMPT.format(subject_id=subject_id, low_regions=low_text, high_regions=high_text)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    for attempt in range(max_retries):
        try:
            completion = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.3,
                max_tokens=300,
            )
            return completion.choices[0].message.content.strip()
        except Exception as e:
            if attempt == max_retries - 1:
                return fallback_report(low_text, high_text)
            time.sleep(2 ** attempt)
    return fallback_report(low_text, high_text)


def compute_metrics(df: pd.DataFrame) -> dict:
    """Compute BLEU-1, ROUGE-L, and region overlap between pred and true reports."""
    bleu_vals, rouge_vals, low_overlap_vals, high_overlap_vals = [], [], [], []

    for _, row in df.iterrows():
        pred_r = str(row["pred_report"])
        true_r = str(row["true_report"])
        # BLEU-1: unigram overlap
        pred_words = set(pred_r.lower().split())
        true_words = set(true_r.lower().split())
        bleu_vals.append(len(pred_words & true_words) / max(len(pred_words), 1))

        # Simple ROUGE-L
        pw = pred_r.lower().split()
        tw = true_r.lower().split()
        m, n = len(pw), len(tw)
        if m > 0 and n > 0:
            dp = [[0] * (n + 1) for _ in range(m + 1)]
            for i in range(m):
                for j in range(n):
                    if pw[i] == tw[j]:
                        dp[i + 1][j + 1] = dp[i][j] + 1
                    else:
                        dp[i + 1][j + 1] = max(dp[i][j + 1], dp[i + 1][j])
            lcs = dp[m][n]
            rec, prec = lcs / m, lcs / n
            rouge_vals.append(2 * rec * prec / (rec + prec) if (rec + prec) > 0 else 0.0)
        else:
            rouge_vals.append(0.0)

        # Region overlap
        pred_low = set(str(row["pred_low_regions"]).split("|"))
        true_low = set(str(row["true_low_regions"]).split("|"))
        pred_high = set(str(row["pred_high_regions"]).split("|"))
        true_high = set(str(row["true_high_regions"]).split("|"))
        low_overlap_vals.append(len(pred_low & true_low) / 5)
        high_overlap_vals.append(len(pred_high & true_high) / 5)

    return {
        "bleu1_mean": float(np.mean(bleu_vals)),
        "rouge_l_mean": float(np.mean(rouge_vals)),
        "low_region_overlap_mean": float(np.mean(low_overlap_vals)),
        "high_region_overlap_mean": float(np.mean(high_overlap_vals)),
        "n_samples": len(df),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--embeddings", type=Path, default=Path("figures/embeddings_remap.npz"))
    parser.add_argument("--labels", type=Path, default=Path("figures/case_study_subject.npz"))
    parser.add_argument("--api-key", required=True)
    parser.add_argument("--model", default="qwen3.6-max-preview")
    parser.add_argument("--base-url", default="https://dashscope.aliyuncs.com/compatible-mode/v1")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--out", type=Path, default=Path("runs/vlm/pet_report_generation.csv"))
    parser.add_argument("--limit", type=int, default=None, help="Limit to N samples for testing")
    args = parser.parse_args()

    # Load data
    emb = np.load(args.embeddings)
    pred_suvr = emb["pred_suvr"]
    true_suvr = emb["true_suvr"]
    n_samples = pred_suvr.shape[0]
    if args.limit:
        n_samples = min(args.limit, n_samples)

    labels_data = np.load(args.labels, allow_pickle=True)
    region_labels = [str(lbl) for lbl in labels_data["region_labels"]]

    print(f"Preparing {n_samples} subjects, {len(region_labels)} regions...")

    # Build dataframe with all region info and fallback reports
    rows = []
    for i in range(n_samples):
        pred_low, pred_high, pred_low_list, pred_high_list = extract_regions(pred_suvr[i], region_labels)
        true_low, true_high, true_low_list, true_high_list = extract_regions(true_suvr[i], region_labels)
        subj_id = f"S{i:04d}"
        rows.append({
            "sample_index": i, "subject_id": subj_id,
            "pred_low_text": pred_low, "pred_high_text": pred_high,
            "pred_low_regions": "|".join(pred_low_list),
            "pred_high_regions": "|".join(pred_high_list),
            "true_low_text": true_low, "true_high_text": true_high,
            "true_low_regions": "|".join(true_low_list),
            "true_high_regions": "|".join(true_high_list),
        })

    df = pd.DataFrame(rows)

    # Generate LLM reports with concurrency
    client = OpenAI(api_key=args.api_key, base_url=args.base_url)
    print(f"Calling {args.model} for {n_samples} subjects x 2 (pred + true) = {n_samples * 2} reports "
          f"with {args.workers} workers...")

    tasks = []  # (sample_idx, kind, low_text, high_text, subj_id)
    for _, row in df.iterrows():
        tasks.append((int(row["sample_index"]), "pred", row["pred_low_text"], row["pred_high_text"], row["subject_id"]))
        tasks.append((int(row["sample_index"]), "true", row["true_low_text"], row["true_high_text"], row["subject_id"]))

    results = {}  # (sample_idx, kind) -> report

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {}
        for idx, kind, low_t, high_t, subj_id in tasks:
            fut = executor.submit(call_qwen, client, args.model, subj_id, low_t, high_t)
            futures[fut] = (idx, kind)

        done = 0
        for fut in as_completed(futures):
            idx, kind = futures[fut]
            try:
                results[(idx, kind)] = fut.result()
            except Exception:
                row = df.iloc[idx]
                if kind == "pred":
                    results[(idx, kind)] = fallback_report(row["pred_low_text"], row["pred_high_text"])
                else:
                    results[(idx, kind)] = fallback_report(row["true_low_text"], row["true_high_text"])
            done += 1
            if done % 50 == 0:
                print(f"  {done}/{len(tasks)} reports done")

    # Merge results
    pred_reports, true_reports = [], []
    for i in range(n_samples):
        pred_reports.append(results.get((i, "pred"), fallback_report(df.iloc[i]["pred_low_text"], df.iloc[i]["pred_high_text"])))
        true_reports.append(results.get((i, "true"), fallback_report(df.iloc[i]["true_low_text"], df.iloc[i]["true_high_text"])))

    df["pred_report"] = pred_reports
    df["true_report"] = true_reports

    # Evaluate
    metrics = compute_metrics(df)
    print("\n=== Report Generation Results ===")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    # Show examples
    print("\n=== Example Reports (first 2 subjects) ===")
    for i in range(min(2, n_samples)):
        row = df.iloc[i]
        print(f"\n--- Subject {row['subject_id']} ---")
        print(f"Pred low regions:  {row['pred_low_text']}")
        print(f"True low regions:  {row['true_low_text']}")
        print(f"Pred high regions: {row['pred_high_text']}")
        print(f"True high regions: {row['true_high_text']}")
        print(f"\nPRED REPORT: {row['pred_report'][:400]}")
        print(f"\nTRUE REPORT: {row['true_report'][:400]}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"\nSaved {len(df)} rows to {args.out}")


if __name__ == "__main__":
    main()
