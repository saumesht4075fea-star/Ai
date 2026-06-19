import requests, torch
from transformers import AutoTokenizer
from model import GPT

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = GPT(tokenizer.vocab_size)
model.load_state_dict(torch.load("ramm_gpt.pt", map_location="cpu"))
model.eval()

def get_wiki(topic):
    try:
        r = requests.get(f"https://en.wikipedia.org/api/rest_v1/page/summary/{topic}", timeout=3)
        return r.json().get("extract", "")
    except: return ""

while True:
    q = input("\nYou: ")
    if q.lower() in ["quit","exit"]: break

    # get knowledge
    topic = q.split()[-1] # simple extraction
    wiki_text = get_wiki(topic)

    prompt = f"Fact: {wiki_text}\nUser: {q}\nAssistant:"
    idx = tokenizer.encode(prompt, return_tensors="pt")
    out = model.generate(idx, max_new_tokens=60)
    answer = tokenizer.decode(out[0], skip_special_tokens=True).split("Assistant:")[-1].strip()
    print("RammAI:", answer)
