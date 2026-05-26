from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


SYSTEM_PROMPT = (
    "You are a medical imaging writing assistant. Convert structured FDG-PET regional "
    "metabolism findings into a concise natural-language research report. Do not diagnose "
    "Alzheimer's disease or any other condition. Do not introduce regions, measurements, "
    "or clinical claims not present in the input. Preserve the low-metabolism and "
    "high-uptake region facts exactly."
)


def build_prompt(row: pd.Series) -> str:
    low_regions = str(row["low_regions"]).replace("|", ", ")
    high_regions = str(row["high_regions"]).replace("|", ", ")
    return f"""Write a concise FDG-PET metabolic summary from the structured findings below.

Subject ID: {row["sample_id"]}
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


def fallback_report(row: pd.Series) -> str:
    low_regions = str(row["low_regions"]).replace("|", ", ")
    high_regions = str(row["high_regions"]).replace("|", ", ")
    return (
        "The FDG-PET regional SUVR pattern shows relatively reduced metabolism in "
        f"{low_regions}. Relatively higher uptake is observed in {high_regions}. "
        "Overall, the scan demonstrates a structured regional metabolic pattern based on "
        "the provided region-wise SUVR findings."
    )


def load_llm(model_path: str):
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise ImportError("LLM verbalization requires torch and transformers.") from exc

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype="auto",
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    return tokenizer, model


def generate_report(tokenizer, model, prompt: str, max_new_tokens: int) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    if hasattr(tokenizer, "apply_chat_template"):
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        text = SYSTEM_PROMPT + "\n\n" + prompt + "\n\nReport:"
    inputs = tokenizer([text], return_tensors="pt").to(model.device)
    output = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=None,
        top_p=None,
    )
    generated = output[0, inputs["input_ids"].shape[1] :]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Verbalize controlled PET region findings with an optional local LLM.")
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model-path", default=None, help="Local Qwen/HF causal LM path. If omitted, uses deterministic fallback text.")
    parser.add_argument("--max-new-tokens", type=int, default=180)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    df = pd.read_csv(args.input_csv)
    if args.limit is not None:
        df = df.head(args.limit).copy()

    tokenizer = model = None
    if args.model_path:
        tokenizer, model = load_llm(args.model_path)

    reports = []
    prompts = []
    for _, row in df.iterrows():
        prompt = build_prompt(row)
        prompts.append(prompt)
        if model is None:
            reports.append(fallback_report(row))
        else:
            reports.append(generate_report(tokenizer, model, prompt, args.max_new_tokens))

    df["report_prompt"] = prompts
    df["natural_report"] = reports
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"wrote {len(df)} rows to {args.out}")


if __name__ == "__main__":
    main()
