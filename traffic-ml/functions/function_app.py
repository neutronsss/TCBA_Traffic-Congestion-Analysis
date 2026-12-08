import json
import logging
import os
import tempfile

import azure.functions as func
import joblib
import numpy as np
import pandas as pd

app = func.FunctionApp(http_auth_level=func.AuthLevel.ANONYMOUS)

BUNDLED_MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")

MODEL_SPECS = {
    "regressor": ("traffic-xgboost-regressor", "xgboost_regressor.pkl"),
    "classifier": ("traffic-xgboost-classifier", "xgboost_classifier.pkl"),
    "label_encoder": ("traffic-label-encoder", "label_encoder.pkl"),
    "kmeans": ("traffic-kmeans", "kmeans_model.pkl"),
    "scaler": ("traffic-kmeans-scaler", "kmeans_scaler.pkl"),
}


def _load_bundled_models():
    models = {
        key: joblib.load(os.path.join(BUNDLED_MODEL_DIR, filename))
        for key, (_, filename) in MODEL_SPECS.items()
    }
    versions = {
        key: {"name": name, "version": "bundled"}
        for key, (name, _) in MODEL_SPECS.items()
    }
    return models, versions


def _load_registry_models():
    from azure.ai.ml import MLClient
    from azure.identity import DefaultAzureCredential

    subscription_id = os.environ.get(
        "AZURE_SUBSCRIPTION_ID", "3510581a-663b-4789-9da5-5f6371bd3d51"
    )
    resource_group = os.environ.get("AZURE_RESOURCE_GROUP", "Project_TCBA")
    workspace_name = os.environ.get("AZURE_ML_WORKSPACE", "ml_kelompok4tcba")

    ml_client = MLClient(
        credential=DefaultAzureCredential(),
        subscription_id=subscription_id,
        resource_group_name=resource_group,
        workspace_name=workspace_name,
    )

    temp_dir = tempfile.mkdtemp(prefix="traffic-models-")
    models = {}
    versions = {}

    for key, (name, filename) in MODEL_SPECS.items():
        model_versions = list(ml_client.models.list(name=name))
        if not model_versions:
            raise ValueError(f"No versions found for model {name}")
        model = max(model_versions, key=lambda item: int(item.version))
        model_dir = os.path.join(temp_dir, key)
        os.makedirs(model_dir, exist_ok=True)
        ml_client.models.download(
            name=name,
            version=model.version,
            download_path=model_dir,
        )

        model_file = None
        for root, _, files in os.walk(model_dir):
            if filename in files:
                model_file = os.path.join(root, filename)
                break

        if not model_file:
            raise FileNotFoundError(
                f"Model file {filename} not found in {model_dir}"
            )

        models[key] = joblib.load(model_file)
        versions[key] = {"name": name, "version": str(model.version)}
        logging.info("Loaded model %s version %s from registry", name, model.version)

    return models, versions


def load_models():
    try:
        models, versions = _load_registry_models()
        logging.info("Loaded models from Azure ML registry")
        return models, versions, "registry", None
    except Exception as exc:
        logging.exception(
            "Failed to load models from Azure ML registry; using bundled models"
        )
        models, versions = _load_bundled_models()
        return models, versions, "bundled", str(exc)


_loaded_models, MODEL_VERSIONS, MODEL_SOURCE, MODEL_LOAD_ERROR = load_models()

regressor = _loaded_models["regressor"]
classifier = _loaded_models["classifier"]
label_encoder = _loaded_models["label_encoder"]
kmeans = _loaded_models["kmeans"]
scaler = _loaded_models["scaler"]

REGRESSOR_FEATURES = [
    "avg_traffic_index",
    "avg_traffic_index_week_ago",
    "avg_jams_count",
    "avg_jams_delay",
    "avg_mins_delay",
    "avg_travel_time_live",
    "avg_travel_time_historic",
    "avg_traffic_index_change",
    "total_observations",
    "lag_1",
    "lag_2",
    "lag_3",
    "hour",
    "day_of_week"
]

CLASSIFIER_FEATURES = [
    "avg_traffic_index_week_ago",
    "avg_jams_count",
    "avg_jams_delay",
    "avg_mins_delay",
    "avg_travel_time_live",
    "avg_travel_time_historic",
    "total_observations",
    "lag_1",
    "lag_2",
    "lag_3",
    "hour",
    "day_of_week"
]

KMEANS_FEATURES = [
    "avg_traffic_index",
    "avg_jams_count",
    "avg_jams_delay",
    "avg_mins_delay",
    "avg_travel_time_live",
    "avg_travel_time_historic",
    "avg_traffic_index_change"
]


def get_input(req, features):
    data = req.get_json()

    if not isinstance(data, dict):
        raise ValueError("Request body harus berupa JSON object.")

    missing = [f for f in features if f not in data]
    if missing:
        raise ValueError(f"Fitur belum lengkap: {missing}")

    values = {}
    for feature in features:
        value = data[feature]
        if isinstance(value, bool):
            raise ValueError(f"{feature} harus berupa angka.")
        values[feature] = float(value)

    if not all(np.isfinite(v) for v in values.values()):
        raise ValueError("Semua fitur harus berupa angka finite.")

    return pd.DataFrame([values], columns=features)


def json_response(body, status_code=200):
    return func.HttpResponse(
        json.dumps(body),
        status_code=status_code,
        mimetype="application/json"
    )


@app.route(route="predict/regressor", methods=["POST"])
def predict_regressor(req: func.HttpRequest) -> func.HttpResponse:
    try:
        X = get_input(req, REGRESSOR_FEATURES)
        prediction = float(regressor.predict(X)[0])

        return json_response({
            "traffic_index_next_observation": prediction,
            "model": "XGBoost Regressor",
            "model_version": MODEL_VERSIONS["regressor"]["version"]
        })

    except (ValueError, TypeError, KeyError) as e:
        return json_response({"error": str(e)}, 400)
    except Exception:
        logging.exception("Regressor prediction failed")
        return json_response({"error": "Prediction failed"}, 500)


@app.route(route="predict/classifier", methods=["POST"])
def predict_classifier(req: func.HttpRequest) -> func.HttpResponse:
    try:
        X = get_input(req, CLASSIFIER_FEATURES)
        prediction = int(classifier.predict(X)[0])
        label = str(label_encoder.inverse_transform([prediction])[0])

        return json_response({
            "traffic_status": label,
            "traffic_status_encoded": prediction,
            "model": "XGBoost Classifier",
            "model_version": MODEL_VERSIONS["classifier"]["version"],
            "label_encoder_version": MODEL_VERSIONS["label_encoder"]["version"]
        })

    except (ValueError, TypeError, KeyError) as e:
        return json_response({"error": str(e)}, 400)
    except Exception:
        logging.exception("Classifier prediction failed")
        return json_response({"error": "Prediction failed"}, 500)


@app.route(route="predict/kmeans", methods=["POST"])
def predict_kmeans(req: func.HttpRequest) -> func.HttpResponse:
    try:
        X = get_input(req, KMEANS_FEATURES)
        X_scaled = scaler.transform(X)
        cluster = int(kmeans.predict(X_scaled)[0])

        return json_response({
            "cluster": cluster,
            "model": "K-Means (k=3)",
            "model_version": MODEL_VERSIONS["kmeans"]["version"],
            "scaler_version": MODEL_VERSIONS["scaler"]["version"]
        })

    except (ValueError, TypeError, KeyError) as e:
        return json_response({"error": str(e)}, 400)
    except Exception:
        logging.exception("KMeans prediction failed")
        return json_response({"error": "Prediction failed"}, 500)


@app.route(route="health", methods=["GET"])
def health(req: func.HttpRequest) -> func.HttpResponse:
    body = {
        "status": "healthy",
        "model_source": MODEL_SOURCE,
        "model_versions": MODEL_VERSIONS,
        "models": [
            "XGBoost Regressor",
            "XGBoost Classifier",
            "K-Means"
        ]
    }
    if MODEL_LOAD_ERROR:
        body["model_load_error"] = MODEL_LOAD_ERROR
    return json_response(body)
