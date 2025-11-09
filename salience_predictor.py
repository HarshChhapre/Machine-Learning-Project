import torch
from model import PMI, KGBERT
from config import Config
from transformers import BertTokenizer

# ---------------------------------------------------
# Define all required configuration attributes
# ---------------------------------------------------
class Args:
    data_dir = "./data"
    model_dir = "c:/Users/chhap/OneDrive/Desktop/MCA/3rd sem/MLProject/output/model.pt"
    output_dir = "./output"
    batch_size = 16
    learning_rate = 1e-5
    epochs = 10
    max_length = 128
    seed = 42
    model = "PMI"

# Initialize config
config = Config(Args)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load tokenizer
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

# Load model
model = PMI(config).to(device)
model.load_state_dict(torch.load(Args.model_dir, map_location=device))
model.eval()

# ---------------------------------------------------
# Function to check salience of user input triplets
# ---------------------------------------------------
def predict_salience(head, relation, tail):
    text = f"{head} {relation} {tail}"
    inputs = tokenizer(text, return_tensors="pt", truncation=True,
                       padding=True, max_length=config.max_length)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    # Remove token_type_ids if model doesn’t expect it
    if "token_type_ids" in inputs:
        del inputs["token_type_ids"]

    with torch.no_grad():
        outputs = model(**inputs)
        pred = torch.sigmoid(outputs).item()
        pred = 1 if pred > 0.5 else 0

    if pred == 1:
        print(f"✅ The triplet ({head}, {relation}, {tail}) is **Salient**")
    else:
        print(f"❌ The triplet ({head}, {relation}, {tail}) is **Not Salient**")



# ---------------------------------------------------
# Main loop for user input
# ---------------------------------------------------
if __name__ == "__main__":
    print("🔮 Triplet Salience Predictor Ready!\n")
    while True:
        h = input("Enter head (or 'exit' to quit): ")
        if h.lower() == "exit":
            break
        r = input("Enter relation: ")
        t = input("Enter tail: ")
        predict_salience(h, r, t)
