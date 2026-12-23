from fastapi.testclient import TestClient
from app import app, config, name, train
import base64
from pathlib import Path

train()
with TestClient(app) as c:
    assert c.get("/").status_code == 200
    assert c.get("/config").json()["name"] == name
    assert c.post("/run", json=[""]).status_code == 422
    x = config["sample"]
    if name == "VisionSort":
        x = [base64.b64encode(Path("Bottle.png").read_bytes()).decode()]
    r = c.post("/run", json=[str(s) for s in x])
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["result"]
    if name in ["FlowDesk", "QuickServe", "SupportSync", "FinTrack"]:
        assert data["rows"]
    if name == "FinTrack":
        assert "350.00" in data["result"]
    if name == "HireIQ":
        assert "tableau" in data["notes"][1]
    if name == "CodeLens":
        assert c.post("/run", json=["def ("]).status_code == 422
    print(name, data)
