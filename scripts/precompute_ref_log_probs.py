"""
Precompute ref_log_probs for offline token-level importance weighting in SFT.

Usage:
    python scripts/precompute_ref_log_probs.py \
        --model_path deepseek-ai/deepseek-coder-6.7b-base \
        --dataset_path path/to/tokenized_dataset \
        --output_path path/to/dataset_with_ref_lp \
        --batch_size 4

The input dataset must already be tokenized (contain input_ids and labels columns).
This script adds a "ref_log_probs" column of shape [seq_len] to each sample,
where position i stores log pi_ref(token_i | token_0..i-1).
"""

import argparse

import torch
import torch.nn.functional as F
from datasets import load_from_disk
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


def collate_fn(batch):
    """Collate batch with left-padding to max length."""
    input_ids = [torch.tensor(x["input_ids"], dtype=torch.long) for x in batch]
    labels = [torch.tensor(x["labels"], dtype=torch.long) for x in batch]
    indices = [x["_index"] for x in batch]

    max_len = max(ids.size(0) for ids in input_ids)

    padded_input_ids = []
    padded_attention_mask = []
    for ids in input_ids:
        pad_len = max_len - ids.size(0)
        padded_input_ids.append(F.pad(ids, (0, pad_len), value=0))
        mask = torch.ones(max_len, dtype=torch.long)
        if pad_len > 0:
            mask[-pad_len:] = 0
        padded_attention_mask.append(mask)

    return {
        "input_ids": torch.stack(padded_input_ids),
        "attention_mask": torch.stack(padded_attention_mask),
        "labels": labels,  # keep as list (variable length)
        "indices": indices,
    }


def main():
    parser = argparse.ArgumentParser(description="Precompute ref_log_probs for offline token weighting")
    parser.add_argument("--model_path", type=str, required=True, help="Path to reference model")
    parser.add_argument("--dataset_path", type=str, required=True, help="Path to tokenized dataset (load_from_disk)")
    parser.add_argument("--output_path", type=str, required=True, help="Path to save dataset with ref_log_probs")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size for inference")
    parser.add_argument("--max_length", type=int, default=None, help="Truncate sequences to this length")
    parser.add_argument("--dtype", type=str, default="float16", choices=["float16", "bfloat16", "float32"])
    args = parser.parse_args()

    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    compute_dtype = dtype_map[args.dtype]

    print(f"Loading model from {args.model_path}...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=compute_dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    print(f"Loading dataset from {args.dataset_path}...")
    dataset = load_from_disk(args.dataset_path)

    # Add index column for tracking
    dataset = dataset.map(lambda x, idx: {"_index": idx}, with_indices=True)

    # Pre-allocate storage
    all_ref_log_probs = [None] * len(dataset)

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
    )

    print("Computing ref_log_probs...")
    with torch.no_grad():
        for batch in tqdm(dataloader):
            input_ids = batch["input_ids"].to(model.device)
            attention_mask = batch["attention_mask"].to(model.device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            logits = outputs.logits.float()  # [bsz, seq_len, vocab]

            # Compute log_probs for each token position
            log_probs = F.log_softmax(logits, dim=-1)  # [bsz, seq_len, vocab]

            for i, idx in enumerate(batch["indices"]):
                seq_len = len(batch["labels"][i])
                # Gather log_probs for each actual token
                # Position j stores log P(token_j | token_0..j-1)
                # logits[:, j, :] predicts token at position j+1
                # So log P(token_j | ...) = log_probs[i, j-1, token_j] for j >= 1
                # For j=0, there's no conditioning, set to 0
                sample_input_ids = batch["input_ids"][i, :seq_len]
                sample_log_probs = log_probs[i, :seq_len, :]  # [seq_len, vocab]

                # ref_log_probs[j] = log P(token_j | token_0..j-1)
                #                  = log_probs[j-1, token_j] for j >= 1
                ref_lp = torch.zeros(seq_len, dtype=torch.float32)
                if seq_len > 1:
                    # log_probs[0..seq_len-2] predicts tokens at positions 1..seq_len-1
                    gathered = sample_log_probs[:-1].gather(
                        dim=-1, index=sample_input_ids[1:].unsqueeze(-1)
                    ).squeeze(-1)
                    ref_lp[1:] = gathered.cpu().float()

                all_ref_log_probs[idx] = ref_lp.tolist()

    # Remove temp index column and add ref_log_probs
    dataset = dataset.remove_columns(["_index"])
    dataset = dataset.add_column("ref_log_probs", all_ref_log_probs)

    print(f"Saving dataset with ref_log_probs to {args.output_path}...")
    dataset.save_to_disk(args.output_path)
    print("Done!")


if __name__ == "__main__":
    main()
