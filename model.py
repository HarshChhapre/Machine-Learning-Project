import torch
import torch.nn as nn
from transformers import BertModel

# ---------------------------
# PMI Model (Simple Baseline)
# ---------------------------
class PMI(nn.Module):
    def __init__(self, config):
        super(PMI, self).__init__()
        self.embedding_dim = 128  # Small dimension for lightweight testing

        # Embedding + classifier for demonstration
        self.embedding = nn.Embedding(30522, self.embedding_dim)  # typical BERT vocab size
        self.fc1 = nn.Linear(self.embedding_dim, 64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64, 1)  # output a single logit for binary classification

    def forward(self, input_ids=None, attention_mask=None):
        """
        input_ids: [batch_size, seq_len]
        """
        # Mean pooling of embeddings
        x = self.embedding(input_ids)
        x = (x * attention_mask.unsqueeze(-1)).sum(dim=1) / attention_mask.sum(dim=1, keepdim=True).clamp(min=1e-9)
        x = self.relu(self.fc1(x))
        logits = self.fc2(x)           # [batch, 1]
        return logits


# ---------------------------
# KGBERT Model (with BERT backbone)
# ---------------------------
class KGBERT(nn.Module):
    def __init__(self, config):
        super(KGBERT, self).__init__()
        # Load pretrained BERT
        self.bert = BertModel.from_pretrained(config.model_dir)
        self.dropout = nn.Dropout(0.2)
        self.classifier = nn.Linear(self.bert.config.hidden_size, 1)

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None):
        """
        input_ids: [batch_size, seq_len]
        attention_mask: [batch_size, seq_len]
        token_type_ids: [batch_size, seq_len]
        """
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        cls_output = outputs.last_hidden_state[:, 0, :]  # [CLS] token representation
        cls_output = self.dropout(cls_output)
        logits = self.classifier(cls_output)
        return logits
