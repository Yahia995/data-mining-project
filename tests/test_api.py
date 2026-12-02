"""API and EmotionPredictor integration tests (DT-8, DT-10, DT-13, DT-16, DT-40, DT-41)."""

from fastapi.testclient import TestClient

from api.main import app
from src.mining.predict import EmotionPredictor

client = TestClient(app)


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


def test_analyze_endpoint_over_limit_returns_422():
    resp = client.post("/analyze", json={"texts": ["مرحبا"] * 101})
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
