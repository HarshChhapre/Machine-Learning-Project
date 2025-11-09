# import torch
# from torch import nn, optim
# from tqdm import tqdm


# def train(model, train_loader, dev_loader, config):
#     print("🚀 Training started...")

#     # ----------------------------------------
#     # 🔍 Check model parameters before training
#     # ----------------------------------------
#     total_params = sum(p.numel() for p in model.parameters())
#     print(f"🧩 Total model parameters: {total_params}")

#     if total_params == 0:
#         print("❌ ERROR: Model has no trainable parameters! Please check model.py.")
#         print("   Hint: Add at least one nn.Linear / BERT / Embedding layer to your model.")
#         return

#     # ----------------------------------------
#     # Define optimizer and loss
#     # ----------------------------------------
#     optimizer = optim.AdamW(model.parameters(), lr=config.learning_rate)
#     criterion = nn.BCEWithLogitsLoss()

#     # ----------------------------------------
#     # Training Loop
#     # ----------------------------------------
#     model.train()
#     for epoch in range(config.epochs):
#         total_loss = 0.0
#         progress_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{config.epochs}", leave=False)

#         for batch in progress_bar:
#             optimizer.zero_grad()

#             # Ensure batch structure
#             if isinstance(batch, dict):
#                 inputs = {k: v.to(config.device) for k, v in batch.items() if k != "labels"}
#                 labels = batch["labels"].to(config.device).float()
#             else:
#                 # Assume tuple: (inputs_dict, labels)
#                 inputs, labels = batch
#                 inputs = {k: v.to(config.device) for k, v in inputs.items()}
#                 labels = labels.to(config.device).float()

#             # Forward pass
#             outputs = model(**inputs)
#             logits = outputs.squeeze(-1)

#             # Compute loss
#             loss = criterion(logits, labels)

#             # Backpropagation
#             loss.backward()
#             optimizer.step()

#             total_loss += loss.item()
#             progress_bar.set_postfix(loss=loss.item())

#         avg_loss = total_loss / len(train_loader)
#         print(f"✅ Epoch {epoch + 1}/{config.epochs} completed | Average Loss: {avg_loss:.4f}")

#         # Validation step (optional)
#         if dev_loader:
#             evaluate(model, dev_loader, config)

#     # ----------------------------------------
#     # Save final trained model
#     # ----------------------------------------
#     torch.save(model.state_dict(), f"{config.output_dir}/model.pt")
#     print(f"💾 Model saved at {config.output_dir}/model.pt")
#     print("🏁 Training completed successfully!\n")


# def test(model, test_loader, config):
#     print("🧪 Testing started...")
#     model.eval()

#     # Load trained model if exists
#     model_path = f"{config.output_dir}/model.pt"
#     try:
#         model.load_state_dict(torch.load(model_path, map_location=config.device))
#         print(f"✅ Loaded trained model from {model_path}")
#     except FileNotFoundError:
#         print("⚠️ No trained model found. Please train first.")
#         return

#     preds, labels = [], []
#     with torch.no_grad():
#         for batch in tqdm(test_loader, desc="Testing", leave=False):
#             if isinstance(batch, dict):
#                 inputs = {k: v.to(config.device) for k, v in batch.items() if k != "labels"}
#                 lbls = batch["labels"].to(config.device).float()
#             else:
#                 inputs, lbls = batch
#                 inputs = {k: v.to(config.device) for k, v in inputs.items()}
#                 lbls = lbls.to(config.device).float()

#             outputs = model(**inputs)
#             logits = outputs.squeeze(-1)
#             probs = torch.sigmoid(logits)

#             preds.extend((probs > 0.5).cpu().numpy())
#             labels.extend(lbls.cpu().numpy())

#     preds = torch.tensor(preds)
#     labels = torch.tensor(labels)
#     acc = (preds == labels).float().mean().item()

#     print(f"✅ Test Accuracy: {acc * 100:.2f}%")
#     print("🏁 Testing completed successfully!\n")


# def evaluate(model, loader, config):
#     """Validation set evaluation during training"""
#     model.eval()
#     criterion = nn.BCEWithLogitsLoss()
#     total_loss = 0.0

#     with torch.no_grad():
#         for batch in loader:
#             if isinstance(batch, dict):
#                 inputs = {k: v.to(config.device) for k, v in batch.items() if k != "labels"}
#                 labels = batch["labels"].to(config.device).float()
#             else:
#                 inputs, labels = batch
#                 inputs = {k: v.to(config.device) for k, v in inputs.items()}
#                 labels = labels.to(config.device).float()

#             outputs = model(**inputs)
#             logits = outputs.squeeze(-1)
#             loss = criterion(logits, labels)
#             total_loss += loss.item()

#     avg_loss = total_loss / len(loader)
#     print(f"📉 Validation Loss: {avg_loss:.4f}")
#     model.train()

import torch
from torch import nn, optim
from tqdm import tqdm


def train(model, train_loader, dev_loader, config):
    """
    Train the model and track train/val loss and accuracy per epoch.
    Returns:
        train_losses, val_losses, train_accuracies, val_accuracies
    """
    print("🚀 Training started...")

    optimizer = optim.AdamW(model.parameters(), lr=config.learning_rate)
    criterion = nn.BCEWithLogitsLoss()

    train_losses, val_losses = [], []
    train_accuracies, val_accuracies = [], []

    for epoch in range(config.epochs):
        model.train()
        total_loss = 0.0
        all_preds, all_labels = [], []

        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config.epochs}", leave=False)

        for batch in progress_bar:
            optimizer.zero_grad()

            # Support dict-style batches
            if isinstance(batch, dict):
                inputs = {k: v.to(config.device) for k, v in batch.items() if k != "labels"}
                labels = batch["labels"].to(config.device).float()
            else:
                inputs, labels = batch
                inputs = {k: v.to(config.device) for k, v in inputs.items()}
                labels = labels.to(config.device).float()

            outputs = model(**inputs).squeeze(-1)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            # Track predictions for accuracy
            probs = torch.sigmoid(outputs)
            preds = (probs > 0.5).float()
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            progress_bar.set_postfix(loss=loss.item())

        # Epoch metrics
        avg_loss = total_loss / len(train_loader)
        train_acc = (torch.tensor(all_preds) == torch.tensor(all_labels)).float().mean().item()

        train_losses.append(avg_loss)
        train_accuracies.append(train_acc)

        print(f"✅ Epoch {epoch+1}/{config.epochs} | Train Loss: {avg_loss:.4f} | Train Acc: {train_acc*100:.2f}%")

        # ------------------ Validation ------------------
        if dev_loader:
            val_loss, val_acc = evaluate(model, dev_loader, config)
            val_losses.append(val_loss)
            val_accuracies.append(val_acc)
            print(f"📉 Validation Loss: {val_loss:.4f} | Validation Acc: {val_acc*100:.2f}%")
        else:
            val_losses.append(None)
            val_accuracies.append(None)

    # Save final model
    torch.save(model.state_dict(), f"{config.output_dir}/model.pt")
    print(f"💾 Model saved at {config.output_dir}/model.pt")
    return train_losses, val_losses, train_accuracies, val_accuracies


def evaluate(model, loader, config):
    """Evaluate on validation/test set"""
    model.eval()
    criterion = nn.BCEWithLogitsLoss()

    total_loss = 0.0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in loader:
            if isinstance(batch, dict):
                inputs = {k: v.to(config.device) for k, v in batch.items() if k != "labels"}
                labels = batch["labels"].to(config.device).float()
            else:
                inputs, labels = batch
                inputs = {k: v.to(config.device) for k, v in inputs.items()}
                labels = labels.to(config.device).float()

            outputs = model(**inputs).squeeze(-1)
            loss = criterion(outputs, labels)
            total_loss += loss.item()

            probs = torch.sigmoid(outputs)
            preds = (probs > 0.5).float()
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(loader)
    acc = (torch.tensor(all_preds) == torch.tensor(all_labels)).float().mean().item()
    model.train()
    return avg_loss, acc


def test(model, test_loader, config):
    """Test set evaluation"""
    print("🧪 Testing started...")
    model.eval()
    try:
        model.load_state_dict(torch.load(f"{config.output_dir}/model.pt", map_location=config.device))
        print(f"✅ Loaded trained model from {config.output_dir}/model.pt")
    except FileNotFoundError:
        print("⚠️ No trained model found. Train first.")
        return

    loss, acc = evaluate(model, test_loader, config)
    print(f"✅ Test Loss: {loss:.4f} | Test Accuracy: {acc*100:.2f}%")
