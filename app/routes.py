from flask import Blueprint, request, jsonify
from app.model import predict_fraud

api = Blueprint("api", __name__)


@api.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        if not data:
            return jsonify({"error": "No input data"}), 400

        result = predict_fraud(data)

        return jsonify(result), 200

    except Exception as e:
        return jsonify({"error": str(e)}), 500
