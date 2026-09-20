import os
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, accuracy_score
from datasets.datamodule import KTDataModule
from models import simpleKT, DKT

def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def get_device(device_str: str = None) -> torch.device:
    if device_str:
        return torch.device(device_str)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def evaluate_epoch(model: nn.Module, dataloader, device: torch.device, loss_fn: nn.Module):
    model.eval()
    total_loss, total_samples = 0.0, 0
    all_preds, all_targets = [], []

    with torch.no_grad():
        for batch in dataloader:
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

    avg_loss = total_loss / max(total_samples, 1)
    if len(all_targets) > 0 and len(np.unique(all_targets)) > 1:
        auc = roc_auc_score(all_targets, all_preds)
        acc = accuracy_score(all_targets, [1 if p >= 0.5 else 0 for p in all_preds])
    else:
        auc, acc = 0.5, 0.5
    return avg_loss, auc, acc

def train(args):
    set_seed(args.seed)
    device = get_device(args.device)
    data_dir = args.data_dir or os.path.join("data", args.dataset_name)
    print(f"Huấn luyện {args.model_name.upper()} trên '{args.dataset_name}' (device: {device})")

    dm = KTDataModule(
        dataset_name=args.dataset_name,
        data_dir=data_dir,
        model_name=args.model_name,
        batch_size=args.batch_size,
        fold=args.fold,
        num_folds=args.num_folds,
        seq_len=args.seq_len,
        num_workers=args.num_workers
    )
    train_loader = dm.train_dataloader()
    val_loader = dm.val_dataloader()

    if args.model_name == "dkt":
        model = DKT(
            num_concepts=dm.num_concepts,
            emb_size=args.d_model,
            hidden_size=args.d_model,
            dropout=args.dropout
        ).to(device)
    else:
        model = simpleKT(
            num_concepts=dm.num_concepts,
            num_questions=dm.num_questions,
            d_model=args.d_model,
            d_ff=args.d_ff,
            n_blocks=args.n_blocks,
            num_attn_heads=args.num_attn_heads,
            dropout=args.dropout,
            final_fc_dim=args.final_fc_dim,
            final_fc_dim2=args.final_fc_dim2,
            seq_len=dm.seq_len,
            emb_type=args.emb_type,
        ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.l2)
    loss_fn = nn.BCELoss(reduction="none")

    os.makedirs(args.save_dir, exist_ok=True)
    best_val_auc = 0.0
    best_ckpt_path = os.path.join(args.save_dir, f"{args.model_name}_{args.dataset_name}_fold_{args.fold}_best.pt")

    for epoch in range(1, args.num_epochs + 1):
        t0 = time.time()
        model.train()
        train_loss, train_samples = 0.0, 0

        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()

            preds = model(batch, train=True)
            targets = batch["shft_rseqs"].float()
            masks = batch["masks"].bool()

            loss = (loss_fn(preds, targets) * masks).sum() / masks.sum().clamp(min=1.0)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item() * masks.sum().item()
            train_samples += masks.sum().item()

        avg_train_loss = train_loss / max(train_samples, 1)
        val_loss, val_auc, val_acc = evaluate_epoch(model, val_loader, device, loss_fn)
        elapsed = time.time() - t0

        print(
            f"Epoch {epoch:02d}/{args.num_epochs:02d} [{elapsed:.1f}s] | "
            f"Train Loss: {avg_train_loss:.4f} | Val Loss: {val_loss:.4f} | Val AUC: {val_auc:.4f} | Val ACC: {val_acc:.4f}"
        )

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save({
                "epoch": epoch,
                "model_name": args.model_name,
                "model_state_dict": model.state_dict(),
                "val_auc": val_auc,
                "val_acc": val_acc,
                "args": vars(args),
                "dataset_name": args.dataset_name,
                "seq_len": dm.seq_len,
                "num_concepts": dm.num_concepts,
                "num_questions": dm.num_questions,
            }, best_ckpt_path)

    print(f"Hoàn tất! Best Val AUC: {best_val_auc:.4f} (lưu tại {best_ckpt_path})")
    return best_ckpt_path

def parse_args():
    parser = argparse.ArgumentParser(description="Huấn luyện mô hình Knowledge Tracing")
    parser.add_argument("--model_name", type=str, default="simplekt", choices=["simplekt", "dkt"])
    parser.add_argument("--dataset_name", type=str, default="assist2017")
    parser.add_argument("--data_dir", type=str, default=None)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--num_folds", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--l2", type=float, default=1e-5)
    parser.add_argument("--num_epochs", type=int, default=5)
    parser.add_argument("--seq_len", type=int, default=None)
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--d_ff", type=int, default=256)
    parser.add_argument("--n_blocks", type=int, default=2)
    parser.add_argument("--num_attn_heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--final_fc_dim", type=int, default=256)
    parser.add_argument("--final_fc_dim2", type=int, default=256)
    parser.add_argument("--emb_type", type=str, default="qid")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--save_dir", type=str, default="checkpoints")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()

if __name__ == "__main__":
    train(parse_args())
