"""Extract HURyC CBC values from the supplied Excel workbook.

This intentionally does not apply reference ranges or unit corrections.  The
SQLite ranges are known to be wrong; this file is a clean extraction for the
later reconciliation step.
"""

import argparse
import csv
import re
from datetime import date, timedelta
from pathlib import Path
from typing import List
from zipfile import ZipFile
from xml.etree import ElementTree as ET


NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
DATE_COLUMNS = {"fecha_hemocultivo", "fecha_ingreso"}
OUTPUT_COLUMNS = [
    "id_hemocultivo",
    "record_id",
    "fecha_hemocultivo",
    "fecha_ingreso",
    "linfocitos",
    "neutrofilos",
    "leucocitos",
    "plaquetas",
    "source_sheet",
    "source_sheet_row",
]


def excel_date(value: str) -> str:
    if not value:
        return ""
    try:
        return (date(1899, 12, 30) + timedelta(days=float(value))).isoformat()
    except ValueError:
        return value


def column_number(reference: str) -> int:
    letters = re.match(r"[A-Z]+", reference).group(0)
    number = 0
    for letter in letters:
        number = number * 26 + ord(letter) - ord("A") + 1
    return number


def shared_strings(archive: ZipFile) -> List[str]:
    root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
    return ["".join(text.text or "" for text in item.iter("{%s}t" % NS["m"]))
            for item in root.findall("m:si", NS)]


def cell_value(cell: ET.Element, strings: List[str]) -> str:
    value = cell.find("m:v", NS)
    if value is None:
        inline = cell.find("m:is", NS)
        return "" if inline is None else "".join(text.text or "" for text in inline.iter("{%s}t" % NS["m"]))
    raw = value.text or ""
    return strings[int(raw)] if cell.attrib.get("t") == "s" else raw


def extract(input_path: Path, output_path: Path) -> int:
    with ZipFile(input_path) as archive:
        strings = shared_strings(archive)
        root = ET.fromstring(archive.read("xl/worksheets/sheet1.xml"))
        rows = root.findall(".//m:sheetData/m:row", NS)
        header = {}
        for cell in rows[0].findall("m:c", NS):
            header[cell_value(cell, strings)] = column_number(cell.attrib["r"])
        missing = sorted(set(OUTPUT_COLUMNS[:8]) - set(header))
        if missing:
            raise ValueError(f"HURyC workbook is missing required columns: {missing}")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        count = 0
        with output_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS)
            writer.writeheader()
            for row in rows[1:]:
                values = {}
                for cell in row.findall("m:c", NS):
                    index = column_number(cell.attrib["r"])
                    values[index] = cell_value(cell, strings)
                record = {
                    column: values.get(header[column], "")
                    for column in OUTPUT_COLUMNS[:8]
                }
                for column in DATE_COLUMNS:
                    record[column] = excel_date(record[column])
                record["source_sheet"] = "Hoja1"
                record["source_sheet_row"] = row.attrib.get("r", "")
                writer.writerow(record)
                count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(f"Extracted {extract(args.input, args.output)} rows to {args.output}")


if __name__ == "__main__":
    main()
