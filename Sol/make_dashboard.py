from pathlib import Path
from dashboard_data import build_payload, to_json
from plotly.offline import get_plotlyjs

css = Path("dashboard.css").read_text(encoding="utf-8")
js = Path("dashboard.js").read_text(encoding="utf-8")

payload = build_payload(
    window_size=51,
    step_size=26,
    max_windows=8,
)

html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>HAR Accelerometer Dashboard</title>
  <style>
  {css}
  </style>
</head>
<body>
  <div id="app"></div>

  <script id="dash-data" type="application/json">{to_json(payload)}</script>

  <script>
  {get_plotlyjs()}
  </script>

  <script>
  {js}
  </script>
</body>
</html>
"""

Path("dashboard.html").write_text(html, encoding="utf-8")
print("Wrote dashboard.html")