"""Validate the downloadable Delivery Tip workbook and its pivot refresh source."""
import re
import sys
from collections import defaultdict
from datetime import date, timedelta
from decimal import Decimal
from statistics import mean, median
from xml.etree import ElementTree
from zipfile import ZipFile


SHEET = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
PIVOT_FIELDS = {"City", "Gated Community", "Housing", "Tip", "Tip Percentage"}


def check_later_orders(tickets):
  """Fit cost-only ordinary least squares on the first 80% of worked dates."""
  dates = sorted({day for day, _, _ in tickets})
  cutoff = dates[len(dates) * 4 // 5]
  fit = [(cost, tip) for day, cost, tip in tickets if day < cutoff]
  later = [(cost, tip) for day, cost, tip in tickets if day >= cutoff]
  if (cutoff, len(fit), len(later)) != (date(2018, 6, 25), 1000, 251):
    raise ValueError("Recheck the date split for the delivery comparison")
  costs, tips = zip(*fit)
  x, y = mean(costs), mean(tips)
  slope = sum((c - x) * (t - y) for c, t in fit) / sum((c - x) ** 2 for c in costs)
  fixed = median(tips)
  baseline = mean(abs(t - fixed) for _, t in later)
  regression = mean(abs(t - (y + slope * (c - x))) for c, t in later)
  if (fixed, round(baseline, 2), round(regression, 2)) != (6, 3.06, 2.61):
    raise ValueError("Recheck the published mean absolute tip errors")


def check_delivery_totals(book):
  # Derive the denominators from source dates. Several tickets can share a date.
  data = ElementTree.fromstring(book.read("xl/worksheets/sheet1.xml"))
  strings = ["".join(item.itertext()) for item in ElementTree.fromstring(book.read("xl/sharedStrings.xml"))]
  rows = data.findall(f"{SHEET}sheetData/{SHEET}row")

  def field(row, col):
    cell = row.find(f"{SHEET}c[@r='{col}{row.get('r')}']")
    value = cell.findtext(f"{SHEET}v")
    return strings[int(value)] if cell.get("t") == "s" else value

  if [field(rows[3], col) for col in "BEFM"] != ["Date", "Cost", "Tip", "City"]:
    raise ValueError("Expected date, tip and city on the Data sheet")
  tips = defaultdict(list)
  dates = defaultdict(set)
  cities = defaultdict(int)
  tickets = []
  for row in rows[4:]:
    worked = date(1899, 12, 30) + timedelta(days=int(Decimal(field(row, "B"))))
    cents = round(Decimal(field(row, "F")) * 100)
    tickets.append((worked, float(field(row, "E")), cents / 100))
    dates[worked.weekday()].add(worked)
    tips[worked.weekday()].append(cents)
    cities[field(row, "M")] += 1

  all_tips = [tip for weekday in tips.values() for tip in weekday]
  if (len(all_tips), sum(map(len, dates.values())), sum(all_tips), median(all_tips)) != (1251, 186, 893349, 600):
    raise ValueError("Recheck the delivery total, dates and median before publishing the dashboard")
  if sorted(cities.values()) != [2, 10, 12, 16, 69, 348, 794]:
    raise ValueError("Recheck the city sample sizes")
  # Monday, Wednesday and Friday in Python weekday order.
  for day, nights, orders, total in [(0, 13, 85, 66582), (2, 8, 45, 36304), (4, 53, 367, 274104)]:
    if (len(dates[day]), len(tips[day]), sum(tips[day])) != (nights, orders, total):
      raise ValueError(f"Weekday {day} changed. Recheck the published comparisons")
  if max(tips, key=lambda day: sum(tips[day]) / len(dates[day])) != 4:
    raise ValueError("Friday must lead by tips per date worked")
  if max(tips, key=lambda day: sum(tips[day]) / len(tips[day])) != 2:
    raise ValueError("Wednesday must lead by tips per delivery")
  check_later_orders(tickets)


def check_workbook(filename):
  with ZipFile(filename) as book:
    check_delivery_totals(book)
    parts = book.namelist()
    workbook = ElementTree.fromstring(book.read("xl/workbook.xml"))
    if len(workbook.findall(f"{SHEET}sheets/{SHEET}sheet")) != 6:
      raise ValueError("The six historical worksheets must be available")
    for folder, prefix in (("pivotTables", "pivotTable"), ("charts", "chart")):
      count = sum(bool(re.fullmatch(rf"xl/{folder}/{prefix}\d+\.xml", p)) for p in parts)
      if count != 9:
        raise ValueError(f"The workbook must preserve its nine {folder}")
    if any(p.startswith(("xl/model/", "xl/externalLinks/")) or p == "xl/connections.xml" for p in parts):
      raise ValueError("The public workbook must refresh from its own worksheet data")
    for p in parts:
      if re.fullmatch(r"customXml/item\d+\.xml", p):
        if ElementTree.fromstring(book.read(p)).tag.startswith("{http://microsoft.data.visualization."):
          raise ValueError("The workbook should use its worksheet map preview")

    tables = {}
    for p in parts:
      if re.fullmatch(r"xl/tables/table\d+\.xml", p):
        table = ElementTree.fromstring(book.read(p))
        tables[table.get("name")] = [col.get("name") for col in table.findall(f"{SHEET}tableColumns/{SHEET}tableColumn")]
    caches = [p for p in parts if re.fullmatch(r"xl/pivotCache/pivotCacheDefinition\d+\.xml", p)]
    if not caches:
      raise ValueError("The workbook must contain its interactive PivotTables")
    for p in caches:
      cache = ElementTree.fromstring(book.read(p))
      fields = [f.get("name") for f in cache.findall(f"{SHEET}cacheFields/{SHEET}cacheField")]
      if len(fields) != len(PIVOT_FIELDS) or set(fields) != PIVOT_FIELDS:
        raise ValueError("Unexpected columns in the downloadable pivot data")
      source = cache.find(f"{SHEET}cacheSource/{SHEET}worksheetSource")
      if source is None or tables.get(source.get("name")) != fields:
        raise ValueError("Pivot refresh must use a worksheet table with the same analytical columns")
    records = [p for p in parts if re.fullmatch(r"xl/pivotCache/pivotCacheRecords\d+\.xml", p)]
    if not records:
      raise ValueError("The workbook must open with its historical pivot data available")
    for p in records:
      data = ElementTree.fromstring(book.read(p))
      rows = data.findall(f"{SHEET}r")
      if len(rows) != int(data.get("count", "0")) or not rows:
        raise ValueError("Incomplete saved pivot data")
      if any(len(row) != len(PIVOT_FIELDS) for row in rows):
        raise ValueError("Saved pivot rows must match the analytical fields")


if __name__ == "__main__":
  check_workbook(sys.argv[1])
  print("Delivery Tip workbook and pivot refresh source verified.")
