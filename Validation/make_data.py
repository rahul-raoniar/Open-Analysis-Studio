"""Creates the synthetic test workbooks. The data are simulated, not real crashes.

crashes.csv is the ground truth that R reads; crashes.xlsx holds the same data
for the app and Python. The outputs are committed, so rerun this only to change them.
"""
import csv
import datetime as dt
import os
import zipfile

import numpy as np
import openpyxl
from openpyxl.cell.rich_text import CellRichText, TextBlock
from openpyxl.cell.text import InlineFont

here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
rng = np.random.default_rng(20261226)
n = 600

speed = rng.choice([30, 40, 50, 60, 80, 100], n)
aadt = np.round(np.exp(rng.normal(9.2, 0.8, n)))
lane = np.round(rng.normal(3.4, 0.25, n), 2)
lighting = rng.choice(["Daylight", "Dark - lit", "Dark - unlit"], n, p=[0.6, 0.25, 0.15])
helmet = rng.choice(["Yes", "No"], n, p=[0.55, 0.45])
vehicles = 1 + rng.poisson(0.8, n)
rating = rng.integers(1, 6, n)
eta = -3.2 + 0.035 * speed + 2.5e-5 * aadt - 0.8 * (helmet == "Yes") + 0.6 * (lighting == "Dark - unlit")
injury = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(int)
latent = eta + rng.logistic(size=n)
severity = np.array(["No injury", "Minor", "Serious", "Fatal"])[np.digitize(latent, [-0.5, 1.0, 2.5])]
start = dt.date(2023, 1, 1)

header = ["crash_id", "crash_date", "speed_limit", "aadt", "lane_width", "lighting",
          "helmet", "vehicles", "road_rating", "injury", "severity"]
rows = []
for i in range(n):
    rows.append([i + 1, start + dt.timedelta(days=int(rng.integers(0, 730))), int(speed[i]), float(aadt[i]),
                 float(lane[i]), str(lighting[i]), str(helmet[i]), int(vehicles[i]), int(rating[i]),
                 int(injury[i]), str(severity[i])])
for i in rng.choice(n, 12, replace=False):
    rows[i][4] = None          # blank lane width
for i in rng.choice(n, 7, replace=False):
    rows[i][3] = "NA"          # typed missing code in a numeric column
for i in rng.choice(n, 5, replace=False):
    rows[i][6] = None

book = openpyxl.Workbook()
sheet = book.active
sheet.title = "Crashes"
sheet.append(header)
for row in rows:
    sheet.append(row)
book.save(os.path.join(here, "crashes.xlsx"))
with open(os.path.join(here, "crashes.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(header)
    w.writerows([["NA" if v is None else v for v in row] for row in rows])

# A workbook with the problems real files have.
book = openpyxl.Workbook()
messy = book.active
messy.title = "Messy & odd"
messy.append([])
messy.append(["site code", "flow", "flow", None, "status", "when", "mixed", "calc", "ok"])
bold = CellRichText("Fa", TextBlock(InlineFont(b=True), "tal"))
data = [
    ["007", "12.5", 1, "a", "Fatal", dt.datetime(2024, 2, 29, 14, 30), 5, "=1+1", True],
    ["008", " 13 ", 2, "b", "fatal ", dt.datetime(1900, 1, 1), "unknown", "=2+2", False],
    None,
    ["010", "1e3", 3, "c", bold, dt.datetime(1900, 3, 1), 7, "=3+3", True],
    ["011", "N/A", 4, "\u00e9t\u00e9 \u9053\u8def", "Minor", dt.datetime(2024, 12, 31), 8, "=4+4", None],
]
for row in data:
    messy.append(row or [])
messy["G3"] = "#DIV/0!"
messy["G3"].data_type = "e"
messy.merge_cells("A9:B9")
hidden = book.create_sheet("Lookup")
hidden.append(["x"])
hidden.append([1])
hidden.sheet_state = "hidden"
book.create_sheet("Blank")
book.save(os.path.join(here, "messy.xlsx"))

# Legal but unusual XML: prefixed tags, inline text, no cell references, 1904 dates.
main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
pkg = "http://schemas.openxmlformats.org/package/2006/relationships"
parts = {
    "[Content_Types].xml": '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>',
    "_rels/.rels": f'<Relationships xmlns="{pkg}"><Relationship Id="a" Type="{rel}/officeDocument" Target="/book/main.xml"/></Relationships>',
    "book/main.xml": f'<x:workbook xmlns:x="{main}" xmlns:q="{rel}"><x:workbookPr date1904="1"/><x:sheets><x:sheet name="S" sheetId="1" q:id="r1"/></x:sheets></x:workbook>',
    "book/_rels/main.xml.rels": f'<Relationships xmlns="{pkg}"><Relationship Id="r1" Type="{rel}/worksheet" Target="../sheets/one.xml"/><Relationship Id="r2" Type="{rel}/styles" Target="styles.xml"/></Relationships>',
    "book/styles.xml": f'<styleSheet xmlns="{main}"><numFmts><numFmt numFmtId="170" formatCode="[$-409]d\\-mmm\\-yy"/><numFmt numFmtId="171" formatCode="[Red]0.0&quot; days&quot;"/></numFmts><cellStyleXfs><xf numFmtId="14"/></cellStyleXfs><cellXfs><xf numFmtId="0"/><xf numFmtId="170"/><xf numFmtId="171"/></cellXfs></styleSheet>',
    "sheets/one.xml": f'<x:worksheet xmlns:x="{main}"><x:sheetData>'
        '<x:row><x:c t="inlineStr"><x:is><x:t>day</x:t></x:is></x:c><x:c t="inlineStr"><x:is><x:t>lag</x:t></x:is></x:c></x:row>'
        '<x:row><x:c s="1"><x:v>0</x:v></x:c><x:c s="2"><x:v>2.5</x:v></x:c></x:row>'
        '<x:row><x:c s="1"><x:v>43889</x:v></x:c><x:c s="2"><x:v>4</x:v></x:c></x:row>'
        '</x:sheetData></x:worksheet>',
}
with zipfile.ZipFile(os.path.join(here, "unusual.xlsx"), "w") as z:
    for name, text in parts.items():
        z.writestr(name, text, zipfile.ZIP_STORED if "styles" in name else zipfile.ZIP_DEFLATED)

# Simulated operating speeds at 250 road sites, for linear regression.
rng = np.random.default_rng(85)
n = 250
limit = rng.choice([50, 60, 80, 100], n)
width = np.round(rng.normal(3.4, 0.3, n), 2)
heavy = np.round(rng.beta(2, 10, n) * 100, 1)
road = rng.choice(["Rural", "Suburban", "Urban"], n, p=[0.4, 0.35, 0.25])
median = rng.choice(["Yes", "No"], n, p=[0.4, 0.6])
speed85 = np.round(18 + 0.72 * limit + 4.5 * width - 0.12 * heavy - 3.5 * (road == "Suburban")
                   - 8 * (road == "Urban") + 2 * (median == "Yes") + rng.normal(0, 5, n), 1)
rows = [["speed85", "speed_limit", "lane_width", "heavy_share", "road_type", "median"]]
for i in range(n):
    rows.append([float(speed85[i]), int(limit[i]), float(width[i]), float(heavy[i]), str(road[i]), str(median[i])])
for i in rng.choice(np.arange(1, n + 1), 6, replace=False):
    rows[i][3] = None
book = openpyxl.Workbook()
for row in rows:
    book.active.append(row)
book.save(os.path.join(here, "speeds.xlsx"))
with open(os.path.join(here, "speeds.csv"), "w", newline="") as f:
    csv.writer(f).writerows([["NA" if v is None else v for v in row] for row in rows])

# Longley (1967): a real, nearly collinear dataset long used to test regression software.
# longley.csv was written by R: write.csv(datasets::longley, row.names = FALSE).
with open(os.path.join(here, "longley.csv")) as f:
    rows = list(csv.reader(f))
book = openpyxl.Workbook()
book.active.append(rows[0])
for row in rows[1:]:
    book.active.append([float(v) for v in row])
book.save(os.path.join(here, "longley.xlsx"))
