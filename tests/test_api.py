"""API and EmotionPredictor integration tests (DT-8, DT-10, DT-13, DT-16, DT-40, DT-41)."""

import io
import pandas as pd
from fastapi.testclient import TestClient

from api.main import app
from src.mining.predict import EmotionPredictor

client = TestClient(app)


def test_root_endpoint():
    resp = client.get("/")
    assert resp.status_code == 200
    data = resp.json()
    assert data["docs"] == "/docs"
    assert data["health"] == "/health"


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert len(data["classes"]) == 6


def test_predict_endpoint_valid_arabic():
    resp = client.post("/predict", json={"text": "راني فرحان بزاف اليوم الحمد لله"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["emotion"] in {"anger", "disgust", "fear", "happy", "sadness", "surprise"}
    assert 0.0 <= data["confidence"] <= 1.0
    assert isinstance(data["uncertain"], bool)
    assert data["uncertain"] is (data["confidence"] < 0.5)
    assert len(data["probabilities"]) == 6
    assert abs(sum(data["probabilities"].values()) - 1.0) < 0.02
    assert isinstance(data["top_features"], list)


def test_predict_endpoint_empty_returns_422():
    resp = client.post("/predict", json={"text": "   "})
    assert resp.status_code == 422


def test_analyze_endpoint_batch():
    texts = [
        "راني خايف بزاف من الامتحان",
        "الحمد لله خبر يفرح القلب",
        "يا ربي واش هذا الظلم",
    ]
    resp = client.post("/analyze", json={"texts": texts})
    assert resp.status_code == 200
    data = resp.json()
    assert data["total"] == 3
    assert len(data["predictions"]) == 3
    assert sum(data["distribution"].values()) == 3
    assert data["predictions"][0]["model_type"] is not None
    assert len(data["predictions"][0]["top_3_emotions"]) == 3


def test_analyze_endpoint_over_limit_returns_422():
    resp = client.post("/analyze", json={"texts": ["مرحبا"] * 101})
    assert resp.status_code == 422


def test_predict_batch_csv_valid():
    csv_bytes = "text\nراني فرحان بزاف اليوم\nراني خايف من الامتحان\n".encode("utf-8")
    resp = client.post(
        "/predict/batch",
        files={"file": ("sample.csv", io.BytesIO(csv_bytes), "text/csv")},
    )
    assert resp.status_code == 200
    assert "text/csv" in resp.headers["content-type"]
    result_df = pd.read_csv(io.StringIO(resp.text))
    assert list(result_df.columns) == ["text", "emotion", "confidence", "uncertain"]
    assert len(result_df) == 2


def test_predict_batch_csv_missing_text_column_returns_422():
    csv_bytes = "content\nمرحبا\n".encode("utf-8")
    resp = client.post(
        "/predict/batch",
        files={"file": ("bad.csv", io.BytesIO(csv_bytes), "text/csv")},
    )
    assert resp.status_code == 422


def test_predict_batch_csv_over_limit_returns_422():
    rows = "\n".join(["مرحبا"] * 1001)
    csv_bytes = f"text\n{rows}\n".encode("utf-8")
    resp = client.post(
        "/predict/batch",
        files={"file": ("too_many.csv", io.BytesIO(csv_bytes), "text/csv")},
    )
    assert resp.status_code == 422


def test_emotion_predictor_edge_cases():
    predictor = EmotionPredictor()
    assert predictor.preprocess("") == ""
    label = predictor.predict("مرحبا")
    assert label in set(predictor.classes_)
    probs = predictor.predict_proba("C'est magnifique")
    assert len(probs) == 6
    details = predictor.predict_with_details("كلمة غير معروفة")
    assert "uncertain" in details
    assert details["uncertain"] is (details["confidence"] < 0.5)


def test_serving_classical_v2_and_ensemble():
    from src.serving.predictor import load_predictor

    cnb_pred = load_predictor("classical_v2")
    assert cnb_pred.available
    assert cnb_pred.model_type == "classical_v2"
    res = cnb_pred.predict_with_details("الحمد لله فرحت بزاف")
    assert res["emotion"] in set(cnb_pred.classes_)
    assert len(res["probabilities"]) == 6

    ens_pred = load_predictor("ensemble")
    assert ens_pred.available
    assert ens_pred.model_type == "ensemble"
    res_e = ens_pred.predict_with_details("الحمد لله فرحت بزاف")
    assert res_e["emotion"] in set(ens_pred.classes_)
    assert len(res_e["probabilities"]) == 6
