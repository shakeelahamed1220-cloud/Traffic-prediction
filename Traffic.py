# =========================
# Traffic Prediction (H/M/L) — Google Colab Final Code
# - Upload your: coimbatore_traffic_synthetic_light.csv
# - Trains a classifier (RandomForest) with proper preprocessing
# - Gradio UI (dropdowns) for predictions
# - Charts for your report
# =========================

# 0) Install deps
!pip -q install gradio scikit-learn joblib pandas matplotlib

# 1) Imports
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import gradio as gr
from datetime import datetime

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# 2) Upload your CSV (run this cell and pick the file)
from google.colab import files
print("Upload: coimbatore_traffic_synthetic_light.csv")
uploaded = files.upload()

# 3) Load data (robust to column case)
csv_name = "coimbatore_traffic_synthetic_light.csv"
df = pd.read_csv(csv_name)
df.columns = [c.strip().lower() for c in df.columns]

# Expected columns in your CSV from earlier steps:
# date, month, day_of_month, day_name, hour, weather, location, zone, traffic_level
required = {"month","day_of_month","day_name","hour","weather","location","zone","traffic_level"}
missing = required - set(df.columns)
if missing:
    raise ValueError(f"Your CSV is missing columns: {missing}. "
                     f"Found columns: {list(df.columns)}")

# 4) Train/test split + pipeline (correct preprocessing)
X = df[["month","day_of_month","day_name","hour","weather","location","zone"]]
y = df["traffic_level"]  # already High/Medium/Low

cat_features = ["day_name","weather","location","zone"]
num_features = ["month","day_of_month","hour"]

preprocess = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_features),
        ("num", "passthrough", num_features),
    ]
)

model = RandomForestClassifier(
    n_estimators=160,
    random_state=42
)

pipe = Pipeline(steps=[("prep", preprocess), ("clf", model)])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

pipe.fit(X_train, y_train)
y_pred = pipe.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print(f"Accuracy: {acc:.3f}")
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix (Low, Medium, High order):\n")
levels = ["Low","Medium","High"]
cm = confusion_matrix(y_test, y_pred, labels=levels)
print(pd.DataFrame(cm, index=[f"true_{l}" for l in levels], columns=[f"pred_{l}" for l in levels]))

# 5) Save compressed model (small file)
joblib.dump(pipe, "traffic_model_pipeline.joblib", compress=3)
print("\nSaved: traffic_model_pipeline.joblib (compressed)")

# 6) Charts for report (matplotlib only)

# 6a) Distribution of classes
# 6) Charts for report (colorful version)

# 6a) Distribution of classes
plt.figure(figsize=(5,4))
counts = df["traffic_level"].value_counts().reindex(levels).fillna(0)
colors = ["green","orange","red"]
plt.bar(counts.index.astype(str), counts.values, color=colors, edgecolor="black")
plt.title("🚦 Traffic Level Distribution", fontsize=14, fontweight="bold")
plt.xlabel("Traffic Level"); plt.ylabel("Count")
for i, v in enumerate(counts.values):
    plt.text(i, v+0.5, str(v), ha="center", fontweight="bold", color=colors[i])
plt.show()

# 6b) Day vs Hour heat map (mean level index)
level_to_num = {"Low":1, "Medium":2, "High":3}
tmp = df.copy()
tmp["lvl"] = tmp["traffic_level"].map(level_to_num)
day_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
pivot = tmp.pivot_table(index="day_name", columns="hour", values="lvl", aggfunc="mean").reindex(day_order)

plt.figure(figsize=(10,4))
cmap = plt.cm.get_cmap("RdYlGn_r")  # red-yellow-green reversed
im = plt.imshow(pivot, aspect="auto", cmap=cmap)

plt.title("📆 Average Traffic Intensity by Day & Hour", fontsize=14, fontweight="bold")
plt.yticks(range(len(pivot.index)), [f"📅 {d}" for d in pivot.index])
plt.xticks(range(len(pivot.columns)), pivot.columns, rotation=90)
plt.colorbar(label="Intensity (1=🟢 Low, 2=🟡 Medium, 3=🔴 High)")
plt.xlabel("⏰ Hour"); plt.ylabel("Day of Week")
plt.tight_layout()
plt.show()

# 6c) Weather vs Level bar
plt.figure(figsize=(6,4))
wd = df.groupby(["weather","traffic_level"]).size().unstack(fill_value=0).reindex(columns=levels)
wd.plot(kind="bar", stacked=False, color=colors, edgecolor="black")

plt.title("🌦️ Weather vs Traffic Level", fontsize=14, fontweight="bold")
plt.xlabel("Weather Condition"); plt.ylabel("Count")
plt.legend(["🟢 Low","🟡 Medium","🔴 High"], title="Traffic Level")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# 7) Build Gradio UI (dropdowns; friendly inputs)
# Prepare dropdown options
day_options = day_order
weather_options = sorted(set(df["weather"].astype(str).unique().tolist()+["Normal"]))
location_options = sorted(df["location"].astype(str).unique().tolist())

# build a location->zone mapping from the dataset
loc_to_zone = df.drop_duplicates(subset=["location"])\
                .set_index("location")["zone"].to_dict()

def parse_date(date_str: str):
    """Accepts DD-MM-YYYY or YYYY-MM-DD; returns (month, day_of_month)."""
    date_str = str(date_str).strip()
    fmts = ["%d-%m-%Y", "%Y-%m-%d", "%d/%m/%Y"]
    for fmt in fmts:
        try:
            dt = datetime.strptime(date_str, fmt)
            return dt.month, dt.day
        except:
            pass
    raise ValueError("Invalid date format. Use DD-MM-YYYY or YYYY-MM-DD.")

def predict_level(date_str, hour, day_name, weather, location):
    try:
        month, day_of_month = parse_date(date_str)
        hour = int(hour)
        zone = loc_to_zone.get(location, "")
        sample = pd.DataFrame([{
            "month": month,
            "day_of_month": day_of_month,
            "day_name": day_name,
            "hour": hour,
            "weather": weather,
            "location": location,
            "zone": zone
        }])
        pred = pipe.predict(sample)[0]

        color_map = {
            "High":  ("🔴🚨", "red"),
            "Medium":("🟡⚠️", "orange"),
            "Low":   ("🟢✅", "green")
        }
        emoji, color = color_map.get(pred, ("❓", "black"))

        return f"""
        <div style='padding:10px;border-radius:12px;background:#f9f9f9;
                    border:2px solid {color};text-align:center;'>
            <h2 style='color:{color};font-size:26px;'>{emoji} Predicted Traffic Level: {pred} {emoji}</h2>
        </div>
        """

    except Exception as e:
        return f"<p style='color:red;'>❌ Error: {e}</p>"


def next_24h_chart(date_str, day_name, weather, location):
    month, day_of_month = parse_date(date_str)
    zone = loc_to_zone.get(location, "")
    hours = list(range(24))
    samples = pd.DataFrame([{
        "month": month,
        "day_of_month": day_of_month,
        "day_name": day_name,
        "hour": h,
        "weather": weather,
        "location": location,
        "zone": zone
    } for h in hours])
    preds = pipe.predict(samples)

    # Map traffic levels
    level_to_num = {"Low":1, "Medium":2, "High":3}
    level_colors = {"Low":"green", "Medium":"orange", "High":"red"}
    y = [level_to_num[p] for p in preds]
    colors = [level_colors[p] for p in preds]

    fig, ax = plt.subplots(figsize=(10,4))

    # Gradient background (green -> yellow -> red)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("traffic", ["green","yellow","red"])
    ax.imshow([[1,2,3]], cmap=cmap, aspect="auto",
              extent=[-0.5, 23.5, 0.5, 3.5], alpha=0.15)

    # Scatter plot with colored points
    ax.scatter(hours, y, c=colors, s=100, edgecolor="black", zorder=3)
    ax.plot(hours, y, linestyle="--", color="gray", alpha=0.5, zorder=2)

    # Styling
    ax.set_yticks([1,2,3])
    ax.set_yticklabels(["🟢 Low","🟡 Medium","🔴 High"], fontsize=11, weight="bold")
    ax.set_xticks(range(0,24,2))
    ax.set_title("📈 24h Traffic Forecast", fontsize=14, weight="bold")
    ax.set_xlabel("⏰ Hour of Day"); ax.set_ylabel("🚦 Level")
    ax.grid(True, alpha=0.3, linestyle="--")

    return fig

with gr.Blocks(title="🚦 Coimbatore Traffic Predictor") as demo:
    gr.Markdown("""
    # 🚗 Coimbatore Traffic Level Predictor
    Predict whether traffic will be **🔴 High, 🟡 Medium, or 🟢 Low**
    """)

    with gr.Row():
        date_in = gr.Textbox(label="📅 Date (DD-MM-YYYY or YYYY-MM-DD)", value="14-08-2025")
        hour_in = gr.Slider(0, 23, value=15, step=1, label="⏰ Hour (0-23)")
    with gr.Row():
        day_in = gr.Dropdown(day_options, value="Friday", label="📆 Day of Week")
        weather_in = gr.Dropdown(weather_options, value=weather_options[0], label="🌦️ Weather")
    location_in = gr.Dropdown(
    choices=location_options,
    value=location_options[0],
    label="🔍 Search Location",
    interactive=True,   # makes it clickable
    filterable=True     # enables typing/search
)


    btn = gr.Button("🚀 Predict Now!", elem_classes="button-primary")
    out_html = gr.HTML(label="🎯 Prediction Result")

    btn.click(predict_level, inputs=[date_in, hour_in, day_in, weather_in, location_in], outputs=out_html)

    gr.Markdown("---")
    gr.Markdown("## 📊 24 Hours Forecast (with colors)")
    btn2 = gr.Button("🌈 Generate 24h Forecast")
    out_plot = gr.Plot()
    btn2.click(next_24h_chart, inputs=[date_in, day_in, weather_in, location_in], outputs=out_plot)

print("Launching UI…")
demo.launch(share=True)
