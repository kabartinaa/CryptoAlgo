from flask import Flask, request, jsonify
import json
import torch

# IMPORT YOUR FUNCTIONS & MODELS HERE
from traceable_model_inference import analyze_crypto_sample, initialize_models, load_features_from_json
from sklearn.preprocessing import LabelEncoder

app = Flask(__name__)

# Load LabelEncoder, dataset, vocab, models only once (for speed)
with open("tcl_crypto_dataset_3000.json", "r") as f:
    full_dataset = json.load(f)

labels = [s["algorithm_name"] for s in full_dataset]
le = LabelEncoder()
le.fit(labels)

all_ids = []
for s in full_dataset:
    all_ids.extend(s.get("opcode_sequence_numeric", []))

vocab_size = max(all_ids) + 1 if all_ids else 1000
models = initialize_models(le, vocab_size)


@app.route("/predict", methods=["POST"])
def predict_algorithm():
    try:
        # Receive uploaded file
        file = request.files["file"]
        data = json.load(file)

        # Prepare sample
        input_sample = {
            "id": "web_uploaded_file",
            "algorithm_name": "UNKNOWN",
            "standard": False,
            "function_list": data.get("function_list", []),
            "protocol_hint": data.get("protocol_hint", "None"),
            **data
        }

        # Run inference
        result = analyze_crypto_sample(input_sample, le, vocab_size, models)

        # Return result to web UI
        return jsonify({"status": "success", "result": result})

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})


@app.route("/")
def home():
    return "Crypto Model API Running"


if __name__ == "__main__":
    app.run(debug=True)
