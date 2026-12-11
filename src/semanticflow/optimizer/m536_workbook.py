"""Minimal, read-only XLSX reader for M5.3.6 review and adjudication workbooks.

The project environment deliberately has no spreadsheet dependency, and M5.3.6 must not
install one over the network. Office Open XML workbooks are ZIP archives of XML parts, so
the standard library is sufficient to read cell values exactly as stored.

The reader keeps each cell's stored type (shared string, inline string, boolean, number,
formula string, error) next to its text. Callers decide how to interpret values; nothing
is coerced here, so an Excel boolean ``TRUE`` is reported as ``kind="b", text="1"`` rather
than silently turned into a string. Formulas are recorded but never evaluated; the cached
result is reported as stored.

Workbooks are untrusted input. Parts declaring a DTD are refused (entity expansion), and
decompressed part sizes are bounded.
"""

from __future__ import annotations

import posixpath
import re
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree

MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKG_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
MAX_PART_BYTES = 32 * 1024 * 1024
_CELL_REF = re.compile(r"^([A-Z]{1,3})([1-9][0-9]*)$")
_ESCAPED_CHAR = re.compile(r"_x([0-9A-Fa-f]{4})_")


class WorkbookFormatError(ValueError):
    """The file is not a readable XLSX workbook of the expected structure."""


@dataclass(frozen=True)
class Cell:
    """One stored cell. ``text`` is the stored value; ``None`` means no value."""

    reference: str
    row: int
    column: int
    kind: str
    text: str | None
    formula: str | None = None

    @property
    def is_blank(self) -> bool:
        return self.text is None or (self.kind in {"s", "inlineStr", "str"} and self.text == "")


@dataclass(frozen=True)
class Sheet:
    name: str
    cells: Mapping[tuple[int, int], Cell]

    @property
    def row_numbers(self) -> tuple[int, ...]:
        return tuple(sorted({row for row, _ in self.cells}))

    def row(self, number: int) -> dict[int, Cell]:
        return {column: cell for (row, column), cell in self.cells.items() if row == number}

    def value(self, row: int, column: int) -> Cell | None:
        return self.cells.get((row, column))

    def header(self, row: int = 1) -> tuple[str, ...]:
        """Return the header texts of ``row`` from column A to the last non-blank cell."""

        cells = self.row(row)
        if not cells:
            raise WorkbookFormatError(f"sheet {self.name!r} has no header row {row}")
        last = max(column for column, cell in cells.items() if not cell.is_blank)
        header: list[str] = []
        for column in range(last + 1):
            cell = cells.get(column)
            if cell is None or cell.is_blank or cell.kind not in {"s", "inlineStr", "str"}:
                raise WorkbookFormatError(
                    f"sheet {self.name!r} header column {column + 1} is blank or not text"
                )
            header.append(str(cell.text))
        return tuple(header)

    def records(self, header_row: int = 1) -> list[tuple[int, dict[str, Cell | None]]]:
        """Return ``(row_number, {header: cell})`` for every row after the header.

        Rows whose cells are all blank are skipped; extra non-blank cells beyond the
        header width are an error, so a misplaced value cannot be ignored silently.
        """

        header = self.header(header_row)
        output: list[tuple[int, dict[str, Cell | None]]] = []
        for number in self.row_numbers:
            if number <= header_row:
                continue
            cells = self.row(number)
            if all(cell.is_blank for cell in cells.values()):
                continue
            overflow = sorted(
                column
                for column, cell in cells.items()
                if column >= len(header) and not cell.is_blank
            )
            if overflow:
                raise WorkbookFormatError(
                    f"sheet {self.name!r} row {number} has values outside the header columns"
                )
            output.append((number, {name: cells.get(index) for index, name in enumerate(header)}))
        return output


@dataclass(frozen=True)
class Workbook:
    sheet_names: tuple[str, ...]
    sheets: Mapping[str, Sheet]

    def sheet(self, name: str) -> Sheet:
        try:
            return self.sheets[name]
        except KeyError as error:
            raise WorkbookFormatError(f"workbook has no sheet named {name!r}") from error


def _column_index(letters: str) -> int:
    value = 0
    for character in letters:
        value = value * 26 + (ord(character) - 64)
    return value - 1


def _unescape(text: str) -> str:
    """Decode OOXML ``_xHHHH_`` escapes (used for control characters such as CR)."""

    return _ESCAPED_CHAR.sub(lambda match: chr(int(match.group(1), 16)), text)


def _read_part(archive: zipfile.ZipFile, name: str) -> ElementTree.Element:
    try:
        info = archive.getinfo(name)
    except KeyError as error:
        raise WorkbookFormatError(f"workbook lacks part {name}") from error
    if info.file_size > MAX_PART_BYTES:
        raise WorkbookFormatError(f"workbook part {name} exceeds the size limit")
    data = archive.read(info)
    if b"<!DOCTYPE" in data or b"<!ENTITY" in data:
        raise WorkbookFormatError(f"workbook part {name} declares a DTD; refusing to parse")
    try:
        return ElementTree.fromstring(data)
    except ElementTree.ParseError as error:
        raise WorkbookFormatError(f"workbook part {name} is not well-formed XML") from error


def _rich_text(element: ElementTree.Element) -> str:
    """Concatenate ``<t>`` runs of a string item, excluding phonetic (``rPh``) runs."""

    parts: list[str] = []
    for child in element:
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "t":
            parts.append(child.text or "")
        elif tag == "r":
            for run_child in child:
                if run_child.tag.rsplit("}", 1)[-1] == "t":
                    parts.append(run_child.text or "")
    return _unescape("".join(parts))


def _resolve_target(base_directory: str, target: str) -> str:
    if target.startswith("/"):
        return target.lstrip("/")
    return posixpath.normpath(posixpath.join(base_directory, target))


def read_workbook(path: Path | str) -> Workbook:
    """Read every worksheet of ``path`` without evaluating formulas or altering values."""

    try:
        archive = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError) as error:
        raise WorkbookFormatError(f"{Path(path).name} is not an XLSX (ZIP) workbook") from error
    with archive:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = _read_part(archive, "xl/sharedStrings.xml")
            shared = [_rich_text(item) for item in root.findall(f"{{{MAIN_NS}}}si")]
        workbook = _read_part(archive, "xl/workbook.xml")
        relationships = _read_part(archive, "xl/_rels/workbook.xml.rels")
        targets = {
            str(rel.get("Id")): str(rel.get("Target"))
            for rel in relationships.findall(f"{{{PKG_REL_NS}}}Relationship")
        }
        sheets_element = workbook.find(f"{{{MAIN_NS}}}sheets")
        if sheets_element is None:
            raise WorkbookFormatError("workbook declares no sheets")
        names: list[str] = []
        sheets: dict[str, Sheet] = {}
        for declaration in sheets_element.findall(f"{{{MAIN_NS}}}sheet"):
            name = str(declaration.get("name"))
            relationship = declaration.get(f"{{{REL_NS}}}id")
            if relationship not in targets:
                raise WorkbookFormatError(f"sheet {name!r} has no relationship target")
            if name in sheets:
                raise WorkbookFormatError(f"duplicate sheet name {name!r}")
            part = _resolve_target("xl", targets[relationship])
            sheets[name] = _read_sheet(name, _read_part(archive, part), shared)
            names.append(name)
    return Workbook(sheet_names=tuple(names), sheets=sheets)


def _read_sheet(name: str, root: ElementTree.Element, shared: list[str]) -> Sheet:
    cells: dict[tuple[int, int], Cell] = {}
    for cell in root.iter(f"{{{MAIN_NS}}}c"):
        reference = str(cell.get("r", ""))
        match = _CELL_REF.match(reference)
        if match is None:
            raise WorkbookFormatError(f"sheet {name!r} has a cell without an A1 reference")
        row = int(match.group(2))
        column = _column_index(match.group(1))
        kind = str(cell.get("t", "n"))
        value_element = cell.find(f"{{{MAIN_NS}}}v")
        formula_element = cell.find(f"{{{MAIN_NS}}}f")
        raw = value_element.text if value_element is not None else None
        if kind == "s":
            if raw is None:
                raise WorkbookFormatError(f"shared-string cell {reference} has no index")
            try:
                text: str | None = shared[int(raw)]
            except (IndexError, ValueError) as error:
                raise WorkbookFormatError(f"cell {reference} has a bad shared index") from error
        elif kind == "inlineStr":
            inline = cell.find(f"{{{MAIN_NS}}}is")
            text = _rich_text(inline) if inline is not None else None
        elif kind == "str":
            text = _unescape(raw) if raw is not None else None
        elif kind in {"b", "n", "e", "d"}:
            text = raw
        else:
            raise WorkbookFormatError(f"cell {reference} has unsupported type {kind!r}")
        if (row, column) in cells:
            raise WorkbookFormatError(f"sheet {name!r} repeats cell {reference}")
        cells[(row, column)] = Cell(
            reference=reference,
            row=row,
            column=column,
            kind=kind,
            text=text,
            # A shared-formula child stores ``<f t="shared" si=".."/>`` without text; it is
            # still a formula, so it is recorded as "" rather than None.
            formula=(formula_element.text or "") if formula_element is not None else None,
        )
    return Sheet(name=name, cells=cells)


def cell_text(cell: Cell | None) -> str:
    """Stored text of a string-like cell; blank cells give ``""``.

    Raises for non-string cells so that numbers, booleans, or errors are never compared
    as if they were reviewer-visible text.
    """

    if cell is None or cell.text is None:
        return ""
    if cell.kind not in {"s", "inlineStr", "str"}:
        raise WorkbookFormatError(f"cell {cell.reference} stores type {cell.kind!r}, not text")
    return cell.text
