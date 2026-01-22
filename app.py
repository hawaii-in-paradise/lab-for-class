import os
os.environ["HF_HOME"] = "/tmp/hf_home"  # set hugging face cache directory

from transformers import pipeline
from flask import Flask, request, jsonify

# initialize flask app and load text generation pipeline
app = Flask(__name__)
generator = pipeline("text-generation", model="distilgpt2")

# endpoint serving text generation via POST requests
@app.route("/generate", methods=["POST"])
def generate():
    # extract prompt text from request json, default to empty string
    prompt = request.json.get("prompt", "")
    # generate output text with distilgpt2, limited to 50 new tokens
    result = generator(prompt, max_new_tokens=50, num_return_sequences=1, truncation=True)
    # return the first generated result as a json response
    return jsonify(result[0])

# run flask app on all network interfaces, port 8000
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)