import ast, base64, io, json, random, re, sys, math
from pathlib import Path
from PIL import Image, ImageDraw
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.metrics import accuracy_score, mean_absolute_error
import joblib

config = json.loads(Path("config.json").read_text(encoding="utf-8"))
name, kind = (config["name"], config["kind"])
app = FastAPI()
model = None


def pixels(im):
    im.load()
    return list(im.convert("L").resize((20, 20)).tobytes())


def drawing(i, label):
    rng = random.Random(i)
    im = Image.new("L", (96, 96), 255)
    d = ImageDraw.Draw(im)
    x, y = (rng.randint(10, 24), rng.randint(12, 22))
    color = rng.randint(0, 125)
    if label == "Bottle":
        d.rectangle((39, y, 57, 44), color)
        d.rounded_rectangle((x + 9, 35, 87 - x, 88), 10, color)
    elif label == "Can":
        d.rounded_rectangle((x + 5, y, 91 - x, 85), 7, color)
        d.ellipse((x + 5, y, 91 - x, y + 10), outline=255, width=2)
    else:
        d.rectangle((x, 30, 96 - x, 80), color)
    if i == 0:
        im.save(label + ".png")
    return pixels(im.rotate(rng.randint(-12, 12), fillcolor=255))


def train():
    X, y = map(list, zip(*json.loads(Path("data.json").read_text(encoding="utf-8"))))
    X = [drawing(a, b) for a, b in zip(X, y)]
    cls = RandomForestRegressor if kind == "number" else RandomForestClassifier
    clf = cls(n_estimators=60, random_state=42)
    groups = [i // 3 for i in range(len(X))]
    a, b = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(
            X, y, groups
        )
    )
    A, B, C, D = ([s[i] for i in idx] for s, idx in [(X, a), (X, b), (y, a), (y, b)])
    clf.fit(A, C)
    pred = clf.predict(B)
    label, score = (
        ("MAE", mean_absolute_error(D, pred))
        if kind == "number"
        else ("Accuracy", accuracy_score(D, pred))
    )
    report = f"{label} {score:.4f} • {len(A)} training / {len(B)} test"
    print(name, report)
    Path("metrics.txt").write_text(report, encoding="utf-8")
    joblib.dump(clf, "local.joblib")


def predict(x):
    global model
    if model is None:
        model = joblib.load("local.joblib")
    if kind == "text" and model[0].transform([x]).nnz == 0:
        return "Unknown — review manually"
    p = model.predict([x])[0]
    return f"{p:,.2f} " + config["unit"] if kind == "number" else str(p)


@app.get("/")
def home():
    return HTMLResponse(Path("index.html").read_text(encoding="utf-8"))


@app.get("/config")
def settings():
    return dict(config, metrics=Path("metrics.txt").read_text(encoding="utf-8"))


@app.post("/run")
def run(values: list[str]):
    try:
        v = [s.strip() for s in values]
        if not (len(v) == len(config["fields"]) and all(v)):
            raise ValueError
        if not all((len(s) <= (3000000 if kind == "image" else 12000) for s in v)):
            raise ValueError
        a = v[0]
        notes = []
        rows = []
        im = Image.open(io.BytesIO(base64.b64decode(a, validate=True)))
        if not im.width * im.height <= 4000000:
            raise ValueError
        result = predict(pixels(im))
        return dict(result=result, notes=notes, rows=rows)
    except (
        AssertionError,
        ValueError,
        OverflowError,
        OSError,
        SyntaxError,
        RecursionError,
        Image.DecompressionBombError,
    ):
        raise HTTPException(422, "Check input format and valid ranges.")


if __name__ == "__main__":
    if "train" in sys.argv:
        train()
    else:
        import uvicorn

        if not Path("local.joblib").exists():
            train()
        uvicorn.run(
            app, host="127.0.0.1", port=int(sys.argv[1]) if len(sys.argv) > 1 else 8765
        )
