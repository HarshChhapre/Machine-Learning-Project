# import os
# import argparse
# import torch
# from torch.utils.data import DataLoader
# from config import Config
# from utils import load_local_dataset
# from model import PMI, KGBERT
# from train_eval import train, test
# import numpy as np

# # ----------------------------
# # SETUP + UTILS
# # ----------------------------
# def set_seed(seed):
#     """Set random seeds for reproducibility."""
#     torch.manual_seed(seed)
#     torch.cuda.manual_seed_all(seed)
#     np.random.seed(seed)


# # ----------------------------
# # ACCURACY FUNCTION
# # ----------------------------
# def extract_logits(outputs):
#     """Extract logits safely from model outputs (works with tuple, dict, or ModelOutput)."""
#     if isinstance(outputs, torch.Tensor):
#         return outputs
#     if isinstance(outputs, (tuple, list)):
#         for el in reversed(outputs):
#             if isinstance(el, torch.Tensor) and el.ndim >= 1:
#                 return el
#         return outputs[0]
#     if hasattr(outputs, "logits"):
#         return outputs.logits
#     if isinstance(outputs, dict) and "logits" in outputs:
#         return outputs["logits"]
#     raise ValueError(f"Cannot extract logits from output type {type(outputs)}")


# def compute_accuracy_from_loader(model, data_loader, device):
#     """
#     Compute accuracy for binary or multi-class classification from a PyTorch DataLoader.
#     Works for HuggingFace-style models and standard PyTorch models.
#     """
#     import numpy as np
#     import torch

#     model.eval()
#     all_preds = []
#     all_labels = []

#     with torch.no_grad():
#         for batch in data_loader:
#             # Try to handle different dataset structures
#             if isinstance(batch, dict):
#                 input_ids = batch.get("input_ids", None)
#                 labels = batch.get("labels", None)
#                 attention_mask = batch.get("attention_mask", None)
#             else:
#                 input_ids, labels = batch
#                 attention_mask = None

#             input_ids = input_ids.to(device)
#             labels = labels.to(device)

#             if attention_mask is not None:
#                 outputs = model(input_ids=input_ids, attention_mask=attention_mask)
#             else:
#                 outputs = model(input_ids)

#             # Extract logits
#             if isinstance(outputs, dict) and "logits" in outputs:
#                 logits = outputs["logits"]
#             elif hasattr(outputs, "logits"):
#                 logits = outputs.logits
#             else:
#                 logits = outputs

#             # Predictions
#             if logits.ndim == 1:
#                 preds = (torch.sigmoid(logits) > 0.5).long()
#             elif logits.size(-1) == 1:
#                 preds = (torch.sigmoid(logits.squeeze(-1)) > 0.5).long()
#             else:
#                 preds = torch.argmax(logits, dim=-1)

#             all_preds.extend(preds.cpu().tolist())
#             all_labels.extend(labels.cpu().tolist())

#     all_preds = np.array(all_preds)
#     all_labels = np.array(all_labels)

#     if len(all_labels) == 0:
#         print("⚠️ No labels found — returning 0.0 accuracy.")
#         return 0.0

#     acc = (all_preds == all_labels).mean()

#     # print(f"⚙️  Debug — Label dist: {np.unique(all_labels, return_counts=True)}")
#     # print(f"⚙️  Debug — Pred dist: {np.unique(all_preds, return_counts=True)}")
#     # print(f"✅ Accuracy: {acc * 100:.2f}%")

#     return acc



# def compute_accuracy_from_loss(train_loss, val_loss):
#     """Compute a derived accuracy metric from average train and validation loss."""
#     if (train_loss + val_loss) == 0:
#         return 0.0
#     acc_from_loss = 1 - (val_loss / (train_loss + val_loss))
#     return max(0.0, min(acc_from_loss, 1.0))  # clamp between 0–1


# # ----------------------------
# # MAIN FUNCTION
# # ----------------------------
# def main():
#     print("🚀 Starting script...")

#     parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
#     parser.add_argument("--do_train", action="store_true", help="Train the model")
#     parser.add_argument("--data_dir", default="./data", help="Path to dataset folder")
#     parser.add_argument("--model_dir", default="bert-base-uncased", help="Model name or path")
#     parser.add_argument("--output_dir", default="./output", help="Where to save models")
#     parser.add_argument("--model", default="PMI", help="Model type: PMI or KGBERT")
#     parser.add_argument("--batch_size", type=int, default=16)
#     parser.add_argument("--learning_rate", type=float, default=1e-5)
#     parser.add_argument("--epochs", type=int, default=20)
#     parser.add_argument("--max_length", type=int, default=128)
#     parser.add_argument("--seed", type=int, default=42)

#     args = parser.parse_args()
#     set_seed(args.seed)

#     # ----------------------------
#     # CONFIGURATION
#     # ----------------------------
#     config = Config(args)
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     config.device = device
#     print(f"✅ Device check: Using {device.type.upper()}")

#     # ----------------------------
#     # LOAD DATASETS
#     # ----------------------------
#     print(f"📁 Data directory: {config.data_dir}")
#     train_path = os.path.join(config.data_dir, "train_triple.jsonl")
#     dev_path = os.path.join(config.data_dir, "dev_triple.jsonl")
#     test_path = os.path.join(config.data_dir, "test_triple.jsonl")

#     def try_load(path, name):
#         try:
#             data = load_local_dataset(path)
#             print(f"✅ Loaded {len(data)} {name} samples")
#             return data
#         except Exception as e:
#             print(f"⚠️ Failed to load {name} data: {e}")
#             return []

#     train_data = try_load(train_path, "train")
#     dev_data = try_load(dev_path, "dev")
#     test_data = try_load(test_path, "test")

#     # ----------------------------
#     # DATALOADERS
#     # ----------------------------
#     train_loader = DataLoader(train_data, batch_size=config.batch_size, shuffle=True) if train_data else []
#     dev_loader = DataLoader(dev_data, batch_size=config.batch_size) if dev_data else []
#     test_loader = DataLoader(test_data, batch_size=config.batch_size) if test_data else []

#     # ----------------------------
#     # MODEL INITIALIZATION
#     # ----------------------------
#     if args.model.lower() == "pmi":
#         model = PMI(config).to(config.device)
#     elif args.model.lower() == "kgbert":
#         model = KGBERT(config).to(config.device)
#     else:
#         raise ValueError("Unsupported model type. Use 'PMI' or 'KGBERT'.")

#     print(f"🧠 Model initialized: {args.model.upper()} on {config.device}")

#     # ----------------------------
#     # TRAIN OR TEST
#     # ----------------------------
#     if args.do_train:
#         print("🎯 Training mode selected...")

#         # train() should now return avg_train_loss, avg_val_loss
#         avg_train_loss, avg_val_loss = train(model, train_loader, dev_loader, config)

#         # Derived accuracy from loss values
#         # loss_based_acc = compute_accuracy_from_loss(avg_train_loss, avg_val_loss)

#         print("\n📊 Training summary:")
#         print(f"   • Average Train Loss: {avg_train_loss:.4f}")
#         print(f"   • Average Validation Loss: {avg_val_loss:.4f}")
#         # print(f"   • Derived Accuracy (from losses): {loss_based_acc * 100:.2f}%")

#         # Optional: prediction-based accuracy
#         print("\n📊 Evaluating prediction accuracy on training set...")
#         acc_pred = compute_accuracy_from_loader(model, train_loader, device)
#         print(f"✅ Accuracy (predictions): {acc_pred * 100:.2f}%\n")

#     else:
#         print("🧪 Testing mode selected...")
#         test(model, test_loader, config)

#         print("\n📊 Evaluating test accuracy...")
#         acc = compute_accuracy_from_loader(model, test_loader, device)
#         print(f"✅ Test Accuracy: {acc * 100:.2f}%\n")

#     print("🏁 Script finished execution.")


# # ----------------------------
# # AUTO-RUN SETUP
# # ----------------------------
# if __name__ == "__main__":
#     import sys

#     os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

#     if len(sys.argv) == 1:
#         print("⚙️ No command-line args detected — defaulting to training mode (PMI model)")
#         sys.argv += ["--do_train", "--model", "PMI"]

#     main()


import os
import argparse
import torch
from torch.utils.data import DataLoader
from config import Config
from utils import load_local_dataset
from model import PMI, KGBERT
from train_eval import train, test
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------
# Main function
# ---------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--do_train", action="store_true")
    parser.add_argument("--data_dir", default="./data")
    parser.add_argument("--output_dir", default="./output")
    parser.add_argument("--model", default="PMI")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model_dir", default="bert-base-uncased")

    args = parser.parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    config = Config(args)
    config.device = device
    os.makedirs(config.output_dir, exist_ok=True)

    # ------------------- Load Data -------------------
    train_dataset = load_local_dataset(os.path.join(config.data_dir, "train_triple.jsonl"), config.max_length)
    dev_dataset = load_local_dataset(os.path.join(config.data_dir, "dev_triple.jsonl"), config.max_length)
    test_dataset = load_local_dataset(os.path.join(config.data_dir, "test_triple.jsonl"), config.max_length)

    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
    dev_loader = DataLoader(dev_dataset, batch_size=config.batch_size)
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size)

    # ------------------- Initialize Model -------------------
    if args.model.lower() == "pmi":
        model = PMI(config).to(device)
    elif args.model.lower() == "kgbert":
        model = KGBERT(config).to(device)
    else:
        raise ValueError("Unsupported model type")

    # ------------------- Train / Test -------------------
    if args.do_train:
        train_losses, val_losses, train_accs, val_accs = train(model, train_loader, dev_loader, config)
        # ------------------- Plot graphs -------------------
        epochs = list(range(1, len(train_losses)+1))
        sns.set(style="whitegrid")

        plt.figure(figsize=(10,4))
        plt.plot(epochs, train_accs, label="Train Accuracy")
        plt.plot(epochs, val_accs, label="Validation Accuracy")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.title("Train vs Validation Accuracy")
        plt.legend()
        plt.show()

        plt.figure(figsize=(10,4))
        plt.plot(epochs, train_losses, label="Train Loss")
        plt.plot(epochs, val_losses, label="Validation Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Train vs Validation Loss")
        plt.legend()
        plt.show()
    else:
        test(model, test_loader, config)


# ------------------- Auto-run -------------------
if __name__ == "__main__":
    import sys
    if len(sys.argv) == 1:
        sys.argv += ["--do_train", "--model", "PMI"]
    main()
