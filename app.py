from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

app = Flask(__name__)
CORS(app)

# GPU থাকলে GPU, না থাকলে CPU - তোমার সার্ভারে GPU থাকলে অটো GPU নিবো
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Running on: {device}")

MODEL = "gpt2"  # তোমার মডেলের নাম এখানে বসাও, যেমন: meta-llama/Llama-2-7b
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL).to(device)

@app.route("/")
def home():
    return send_from_directory(".", "index.html")

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    topic = data.get("message", "lion")

    # ৫০০ শব্দের বড় গল্পের জন্য প্রম্পট - এটাই আসল জাদু
    prompt = f"Write a beautiful, detailed, interesting story about {topic} in Bengali, about 500 words. Start with an interesting beginning, add a problem in the middle, create suspense, and end with a good moral lesson. Story:"

    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=650,  # ৫০০ শব্দের জন্য
        min_new_tokens=450,
        temperature=0.8,
        top_p=0.95,
        do_sample=True,
        repetition_penalty=1.1,
        pad_token_id=tokenizer.eos_token_id
    )
    story = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return jsonify({"reply": story.strip()})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)
