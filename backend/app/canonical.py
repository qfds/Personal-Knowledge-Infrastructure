"""Canonical JSON structures shared by all parsers and ingestion."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ContentUnit:
    unit_type: str
    ordinal: int
    text_content: str
    title: str | None = None
    page_no: int | None = None
    slide_no: int | None = None
    sheet_name: str | None = None
    section: str | None = None
    cell_range: str | None = None
    parent_ordinal: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "unit_type": self.unit_type,
            "ordinal": self.ordinal,
            "title": self.title,
            "text_content": self.text_content,
            "page_no": self.page_no,
            "slide_no": self.slide_no,
            "sheet_name": self.sheet_name,
            "section": self.section,
            "cell_range": self.cell_range,
            "parent_ordinal": self.parent_ordinal,
            "metadata": self.metadata,
        }


@dataclass
class TabularObject:
    table_name: str
    columns: list[str]
    rows: list[list[str]]
    sheet_name: str | None = None
    cell_range: str | None = None
    formulas: list[dict[str, Any]] = field(default_factory=list)
    data_artifact_uri: str | None = None
    description: str | None = None

    def to_dict(self) -> dict:
        return {
            "table_name": self.table_name,
            "sheet_name": self.sheet_name,
            "cell_range": self.cell_range,
            "columns": self.columns,
            "rows": self.rows,
            "formulas": self.formulas,
            "data_artifact_uri": self.data_artifact_uri,
            "description": self.description,
        }


@dataclass
class ParsedDocument:
    file_name: str
    extension: str
    title: str
    units: list[ContentUnit] = field(default_factory=list)
    tables: list[TabularObject] = field(default_factory=list)
    emails: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_canonical(self, document_id: str | None = None, version_id: str | None = None) -> dict:
        return {
            "document_id": document_id,
            "version_id": version_id,
            "title": self.title,
            "source_type": self.extension.lstrip(".").upper(),
            "metadata": self.metadata,
            "content": [u.to_dict() for u in self.units],
            "tables": [t.to_dict() for t in self.tables],
            "emails": self.emails,
        }
