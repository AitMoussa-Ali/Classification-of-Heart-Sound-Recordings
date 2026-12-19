import time
import torch
import mlflow
import mlflow.pytorch

from Tracking import mlflow_config

MODELS = {
    "ResNet-MIL": "models:/Res1dNet31MIL_Final_3s/2",
    "TimeMIL": "models:/Res1dNet31TIME_MIL_Final_3s/3",
}

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

# 1 enregistrement, 10 segments, 3000 samples par segment
bag = torch.randn(1, 10, 3000).to(device)

for name, uri in MODELS.items():

    print(f"\nTesting {name}")
    print(f"Model URI: {uri}")

    model = mlflow.pytorch.load_model(
        uri,
        map_location=device
    )

    model = model.to(device)
    model.eval()

    with torch.inference_mode():

        # Warm-up
        for _ in range(3):
            model(bag)

        if device.type == "cuda":
            torch.cuda.synchronize()

        start = time.perf_counter()

        logits = model(bag)

        if device.type == "cuda":
            torch.cuda.synchronize()

        elapsed = time.perf_counter() - start

        probabilities = torch.sigmoid(logits)

    assert logits.shape == (1, 1)
    assert torch.isfinite(logits).all()

    print("Input shape:", bag.shape)
    print("Output shape:", logits.shape)
    print("Logit:", logits.item())
    print("Probability:", probabilities.item())
    print(f"Inference latency: {elapsed * 1000:.2f} ms")

    del model

    print("Smoke test: PASSED")