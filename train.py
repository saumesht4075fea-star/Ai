from datasets import load_dataset
from transformers import AutoTokenizer
import torch
from model import GPT

tokenizer = AutoTokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token

# PHASE 1: knowledge from Wikipedia
print("Loading Wikipedia...")
wiki = load_dataset("wikipedia", "20220301.en", split="train[:1%]") # start small
def tokenize(ex): return tokenizer(ex["text"], truncation=True, max_length=512)
wiki_tok = wiki.map(tokenize, batched=True, remove_columns=["text"])

model = GPT(tokenizer.vocab_size)
opt = torch.optim.AdamW(model.parameters(), lr=3e-4)

print("Training on Wikipedia...")
for epoch in range(1):
    for batch in wiki_tok.iter(batch_size=4):
        x = torch.tensor(batch["input_ids"])[:,:-1]
        y = torch.tensor(batch["input_ids"])[:,1:]
        _, loss = model(x, y)
        loss.backward(); opt.step(); opt.zero_grad()

# PHASE 2: human talking style
print("Fine-tuning on conversations...")
dialog = load_dataset("daily_dialog", split="train[:10%]")
def format_dialog(ex):
    text = f"User: {ex['dialog'][0]}\nAssistant: {ex['dialog'][1]}"
    return tokenizer(text, truncation=True, max_length=512)
dialog_tok = dialog.map(format_dialog, remove_columns=dialog.column_names)

for epoch in range(2):
    for batch in dialog_tok.iter(batch_size=4):
        x = torch.tensor(batch["input_ids"])[:,:-1]
        y = torch.tensor(batch["input_ids"])[:,1:]
        _, loss = model(x, y)
        loss.backward(); opt.step(); opt.zero_grad()

torch.save(model.state_dict(), "ramm_gpt.pt")
print("Saved model")
