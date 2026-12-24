"""PDF parser using pypdf: page-level parent units + paragraph sub-units."""
from __future__ import annotations
import logging
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

log = logging.getLogger("knowbase.pdf_parser")

from pypdf import PdfReader

from ..canonical import ContentUnit, ParsedDocument


def _clean_page(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def parse_pdf(path: str | Path) -> ParsedDocument:
    path = Path(path)
    reader = PdfReader(str(path))
    meta = reader.metadata or {}
    title = str(meta.get("/Title") or "").strip() or path.stem

    result = ParsedDocument(
        file_name=path.name,
        extension=path.suffix.lower(),
        title=title,
        metadata={
            "parser": "pdf_parser",
            "parser_version": "1.0",
            "page_count": len(reader.pages),
            "author": str(meta.get("/Author") or "").strip() or None,
        },
    )

    ordinal = 0
    no_text_pages: list[int] = []
    for idx, page in enumerate(reader.pages, start=1):
        try:
            raw = page.extract_text() or ""
        except Exception:
            raw = ""
        cleaned = _clean_page(raw)
        if not cleaned:
            # Scanned/image page: do not pretend it was parsed.  OCR is
            # attempted after the text pass; pages that cannot be OCRed
            # stay recorded as needs_ocr_pages in metadata.
            no_text_pages.append(idx)
            continue
        page_label = f"第 {idx} 页"
        page_ord = ordinal
        page_text = cleaned[:4000] if len(cleaned) <= 4000 else cleaned[:400] + "\n…"
        page_meta: dict = {"full_length": len(cleaned)}
        if len(cleaned) > 4000:
            # S1-14: page parent unit keeps only the first 400 chars +
            # ellipsis; child paragraph units below retain the full text.
            trunc_record = {
                "kind": "page_text",
                "location": f"page {idx}",
                "truncated": True,
                "original_count": len(cleaned),
                "kept_count": 400,
                "position": {"char_offset": 400, "kept_prefix_chars": 400, "dropped_chars": len(cleaned) - 400},
                "note": "page parent unit keeps the first 400 chars + ellipsis; child paragraph units retain the full page text",
            }
            page_meta["truncated"] = True
            page_meta["truncation"] = trunc_record
            result.metadata.setdefault("truncations", []).append(trunc_record)
            result.metadata["truncated"] = True
        result.units.append(ContentUnit(
            unit_type="page",
            ordinal=ordinal,
            title=page_label,
            text_content=page_text,
            page_no=idx,
            section=page_label,
            metadata=page_meta,
        ))
        ordinal += 1

        # Split long page into semantic paragraphs / blocks for fine-grained recall
        if len(cleaned) > 600:
            blocks = [b.strip() for b in re.split(r"\n{2,}", cleaned) if b.strip()]
            if len(blocks) == 1:
                blocks = [cleaned[i:i + 700] for i in range(0, len(cleaned), 600)]
            for blk in blocks:
                result.units.append(ContentUnit(
                    unit_type="paragraph",
                    ordinal=ordinal,
                    text_content=blk,
                    page_no=idx,
                    section=page_label,
                    parent_ordinal=page_ord,
                ))
                ordinal += 1

    if no_text_pages:
        _ocr_no_text_pages(result, path, no_text_pages, ordinal)
    result.metadata["extracted_units"] = len(result.units)
    return result


def _ocr_no_text_pages(result: ParsedDocument, path: Path,
                       pages: list[int], ordinal: int) -> None:
    """OCR scanned PDF pages via poppler rendering + RapidOCR.

    Without poppler (pdftoppm) or without the OCR engine, the pages are
    recorded as needs_ocr with the reason -- never faked as parsed.
    KNOWBASE_PDF_OCR=0 disables the attempt explicitly.
    """
    meta = result.metadata
    meta["needs_ocr_pages"] = list(pages)
    meta["needs_ocr_page_count"] = len(pages)
    if os.getenv("KNOWBASE_PDF_OCR", "1").strip().lower() in (
            "0", "false", "no", "off"):
        meta["ocr_status"] = "disabled_by_env"
        meta["needs_ocr"] = True
        return
    from .ocr_parser import ocr_image, ocr_image_bytes
    ocr_done: list[int] = []
    ocr_failed: dict[str, str] = {}
    # 1) Embedded page images (scanned PDFs: one image per page).  No
    #    poppler/rendering dependency and no download needed.
    try:
        reader = PdfReader(str(path))
    except Exception as exc:  # noqa: BLE001
        reader = None
        log.warning("PDF reopen for OCR failed %s: %s", path.name, exc)
    remaining_pages = []
    for page_no in pages:
        texts, confs, lines_total, errors = [], [], 0, []
        if reader is not None:
            try:
                images = list(reader.pages[page_no - 1].images)
            except Exception as exc:  # noqa: BLE001 - recorded per page
                images = []
                errors.append(f"embedded_extract_failed: {exc}")
            for im in images:
                suffix = Path(im.name).suffix or ".png"
                outcome = ocr_image_bytes(im.data, suffix)
                if outcome["text"]:
                    texts.append(outcome["text"])
                    if outcome["mean_confidence"] is not None:
                        confs.append(outcome["mean_confidence"])
                    lines_total += outcome["line_count"]
                else:
                    errors.append(f"{outcome['ocr_status']}: {outcome['reason']}")
        if texts:
            mean_conf = round(sum(confs) / len(confs), 4) if confs else None
            result.units.append(ContentUnit(
                unit_type="ocr_text", ordinal=ordinal,
                title=f"第 {page_no} 页（OCR）",
                text_content="\n".join(texts), page_no=page_no,
                section=f"第 {page_no} 页",
                metadata={"ocr_mean_confidence": mean_conf,
                          "ocr_line_count": lines_total,
                          "ocr_source": "embedded_image",
                          "ocr_low_confidence": bool(
                              mean_conf is not None and mean_conf < 0.6)}))
            ordinal += 1
            ocr_done.append(page_no)
        else:
            remaining_pages.append(page_no)
            if errors:
                ocr_failed[str(page_no)] = "; ".join(errors)
    # 2) Render fallback via poppler when available.
    pdftoppm = shutil.which("pdftoppm")
    if remaining_pages and pdftoppm:
        with tempfile.TemporaryDirectory(prefix="kb-pdf-ocr-") as tmp:
            for page_no in list(remaining_pages):
                prefix = str(Path(tmp) / f"page{page_no}")
                try:
                    subprocess.run(
                        [pdftoppm, "-f", str(page_no), "-l", str(page_no),
                         "-png", "-r", "200", "-singlefile", str(path), prefix],
                        capture_output=True, timeout=120, check=True)
                except Exception as exc:  # noqa: BLE001
                    ocr_failed[str(page_no)] = f"render_failed: {exc}"
                    continue
                img = Path(prefix + ".png")
                if not img.exists():
                    ocr_failed[str(page_no)] = "render_produced_no_image"
                    continue
                outcome = ocr_image(img)
                if outcome["text"]:
                    result.units.append(ContentUnit(
                        unit_type="ocr_text", ordinal=ordinal,
                        title=f"第 {page_no} 页（OCR）",
                        text_content=outcome["text"], page_no=page_no,
                        section=f"第 {page_no} 页",
                        metadata={
                            "ocr_mean_confidence": outcome["mean_confidence"],
                            "ocr_line_count": outcome["line_count"],
                            "ocr_source": "pdftoppm_render",
                            "ocr_low_confidence": outcome["low_confidence"]}))
                    ordinal += 1
                    ocr_done.append(page_no)
                    ocr_failed.pop(str(page_no), None)
                else:
                    ocr_failed[str(page_no)] = (
                        f"{outcome['ocr_status']}: {outcome['reason']}")
    elif remaining_pages and not pdftoppm:
        for page_no in remaining_pages:
            ocr_failed.setdefault(
                str(page_no),
                "no embedded image OCR text and pdftoppm unavailable")
    meta["ocr_pages_done"] = ocr_done
    if ocr_failed:
        meta["ocr_pages_failed"] = ocr_failed
    remaining = [p for p in pages if p not in ocr_done]
    meta["needs_ocr_pages"] = remaining
    meta["needs_ocr_page_count"] = len(remaining)
    meta["needs_ocr"] = bool(remaining)
    meta["ocr_status"] = ("ok" if not remaining else
                          "partial" if ocr_done else "failed")
    if remaining:
        log.warning("PDF %s: %d page(s) still need OCR: %s",
                    path.name, len(remaining), remaining)
