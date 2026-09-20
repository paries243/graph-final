import os
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, accuracy_score
from datasets.datamodule import KTDataModule
from models import simpleKT, DKT

def get_device(device_str: str = None) -> torch.device:
    if device_str:
        return torch.device(device_str)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def evaluate(args):
    device = get_device(args.device)
    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"Không tìm thấy checkpoint: {args.checkpoint}")

    checkpoint = torch.load(args.checkpoint, map_location=device)
    saved_args = checkpoint.get("args", {})
    model_name = args.model_name or checkpoint.get("model_name", "simplekt")
    dataset_name = args.dataset_name or checkpoint.get("dataset_name", "assist2017")
    data_dir = args.data_dir or os.path.join("data", dataset_name)

    print(f"Đánh giá {model_name.upper()} trên '{dataset_name}' (device: {device})")
    num_concepts = checkpoint["num_concepts"]
    num_questions = checkpoint["num_questions"]
    seq_len = checkpoint.get("seq_len", saved_args.get("seq_len", 500))
    fold = saved_args.get("fold", 0)

    dm = KTDataModule(
        dataset_name=dataset_name,
        data_dir=data_dir,
        model_name=model_name,
        batch_size=args.batch_size,
        fold=fold,
        seq_len=seq_len
    )
    test_loader = dm.test_dataloader()

    if model_name == "dkt":
        model = DKT(
            num_concepts=num_concepts,
            emb_size=saved_args.get("d_model", 256),
            hidden_size=saved_args.get("d_model", 256),
            dropout=saved_args.get("dropout", 0.1)
        ).to(device)
    else:
        model = simpleKT(
            num_concepts=num_concepts,
            num_questions=num_questions,
            d_model=saved_args.get("d_model", 256),
            d_ff=saved_args.get("d_ff", 256),
            n_blocks=saved_args.get("n_blocks", 2),
            num_attn_heads=saved_args.get("num_attn_heads", 4),
            dropout=saved_args.get("dropout", 0.1),
            final_fc_dim=saved_args.get("final_fc_dim", 256),
            final_fc_dim2=saved_args.get("final_fc_dim2", 256),
            seq_len=seq_len,
            emb_type=saved_args.get("emb_type", "qid"),
        ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    loss_fn = nn.BCELoss(reduction="none")
    total_loss, total_samples = 0.0, 0
    all_preds, all_targets = [], []

    with torch.no_grad():
        for batch in test_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            preds = model(batch)
            targets = batch["shft_rseqs"].float()
            masks = batch["masks"].bool()

            loss = (loss_fn(preds, targets) * masks).sum()
            num_valid = masks.sum().item()

            if num_valid > 0:
                total_loss += loss.item()
                total_samples += num_valid
                all_preds.extend(preds[masks].cpu().numpy().tolist())
                all_targets.extend(targets[masks].cpu().numpy().tolist())

    test_loss = total_loss / max(total_samples, 1)
    test_auc = roc_auc_score(all_targets, all_preds)
    test_acc = accuracy_score(all_targets, [1 if p >= 0.5 else 0 for p in all_preds])

    print(f"Test Loss: {test_loss:.4f} | Test AUC: {test_auc:.4f} | Test ACC: {test_acc:.4f} (Samples: {total_samples:,})")

    results = {
        "model_name": model_name,
        "dataset_name": dataset_name,
        "test_loss": float(test_loss),
        "test_auc": float(test_auc),
        "test_acc": float(test_acc),
        "val_auc": float(checkpoint.get("val_auc", 0.0)),
        "val_acc": float(checkpoint.get("val_acc", 0.0)),
    }

    if args.save_result:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_result)), exist_ok=True)
        with open(args.save_result, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    return results

def parse_args():
    parser = argparse.ArgumentParser(description="Đánh giá mô hình Knowledge Tracing")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--model_name", type=str, default=None, choices=["simplekt", "dkt"])
    parser.add_argument("--dataset_name", type=str, default=None)
    parser.add_argument("--data_dir", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--save_result", type=str, default=None)
    return parser.parse_args()

if __name__ == "__main__":
    evaluate(parse_args())
