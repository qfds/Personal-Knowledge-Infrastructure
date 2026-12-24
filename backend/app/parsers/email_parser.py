"""EML email parser using Python standard library email module."""
from __future__ import annotations
import email
import re
from email import policy
from email.header import decode_header
from html.parser import HTMLParser
from pathlib import Path

from ..canonical import ContentUnit, ParsedDocument
from .attachments import attachment_stats, parse_attachments


class _HTMLStripper(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts: list[str] = []
        self._skip = False

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self._skip = True

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self._skip = False
        if tag in ("p", "br", "div", "li", "tr"):
            self.parts.append("\n")

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)


def _html_to_text(raw: str) -> str:
    s = _HTMLStripper()
    s.feed(raw)
    return re.sub(r"\n{3,}", "\n\n", "".join(s.parts)).strip()


def _normalize_subject(subj: str) -> str:
    return re.sub(r"^(?:(?:re|fw|fwd|回复|转发)\s*[:：]\s*)+", "", subj.strip(), flags=re.IGNORECASE).strip()


def parse_eml(path: str | Path, _depth: int = 0) -> ParsedDocument:
    path = Path(path)
    raw = path.read_bytes()
    msg = email.message_from_bytes(raw, policy=policy.default)

    subject = str(msg.get("Subject") or path.stem).strip()
    sender = str(msg.get("From") or "").strip()
    recipients = str(msg.get("To") or "").strip()
    cc = str(msg.get("Cc") or "").strip()
    date_str = str(msg.get("Date") or "").strip()
    message_id = str(msg.get("Message-ID") or "").strip()
    in_reply_to = str(msg.get("In-Reply-To") or "").strip()
    references = str(msg.get("References") or "").strip()

    thread_key = (references.split()[0] if references else in_reply_to) or message_id or _normalize_subject(subject)

    plain_parts: list[str] = []
    html_parts: list[str] = []
    attachments: list[dict] = []
    att_items: list[dict] = []

    if msg.is_multipart():
        # Stack traversal: do NOT descend into attachment / nested-message
        # subtrees (their inner parts are not this email's body).
        stack = list(msg.iter_parts()) if hasattr(msg, "iter_parts") else []
        while stack:
            part = stack.pop(0)
            disp = str(part.get_content_disposition() or "")
            ctype = part.get_content_type()
            fname = part.get_filename()
            if fname or disp == "attachment" or ctype == "message/rfc822":
                if ctype == "message/rfc822":
                    decoded = part.get_payload(decode=True)
                    if decoded and (b"Subject:" in decoded[:2000] or b"From:" in decoded[:2000]):
                        payload = decoded
                    else:
                        inner = part.get_payload()
                        payload = inner[0].as_bytes() if isinstance(inner, list) and inner else (decoded or b"")
                    fname = fname or "nested.eml"
                else:
                    payload = part.get_payload(decode=True) or b""
                att_items.append({"filename": fname or "unnamed",
                                  "content_type": ctype, "data": payload})
                continue
            if part.is_multipart():
                stack = list(part.iter_parts()) + stack
                continue
            if ctype == "text/plain":
                try:
                    plain_parts.append(part.get_content())
                except Exception:
                    pass
            elif ctype == "text/html":
                try:
                    html_parts.append(part.get_content())
                except Exception:
                    pass
    else:
        ctype = msg.get_content_type()
        try:
            body_val = msg.get_content()
            if ctype == "text/html":
                html_parts.append(str(body_val))
            else:
                plain_parts.append(str(body_val))
        except Exception:
            pass

    body_text = "\n\n".join(p.strip() for p in plain_parts if p and p.strip())
    if not body_text and html_parts:
        body_text = _html_to_text("\n".join(html_parts))

    header_summary = f"主题: {subject}\n发件人: {sender}\n收件人: {recipients}"
    if cc:
        header_summary += f"\n抄送: {cc}"
    if date_str:
        header_summary += f"\n时间: {date_str}"
    if att_items:
        header_summary += f"\n附件: {', '.join(a['filename'] for a in att_items)}"

    att_units, att_tables, attachments = parse_attachments(
        att_items, parent_subject=subject, parent_message_id=message_id,
        depth=_depth)
    att_stats = attachment_stats(attachments)

    result = ParsedDocument(
        file_name=path.name,
        extension=path.suffix.lower(),
        title=subject,
        emails=[{
            "message_id": message_id,
            "thread_key": thread_key,
            "sender": sender,
            "recipients": recipients,
            "cc": cc,
            "subject": subject,
            "sent_at": date_str,
            "in_reply_to": in_reply_to,
            "attachments": attachments,
        }],
        metadata={
            "parser": "email_parser",
            "parser_version": "1.0",
            "thread_key": thread_key,
            **att_stats,
            "has_body": bool(body_text),
        },
    )

    parent_ord = 0
    result.units.append(ContentUnit(
        unit_type="email_header",
        ordinal=0,
        title=subject,
        text_content=header_summary,
        section=subject,
        metadata={"sender": sender, "sent_at": date_str, "thread_key": thread_key},
    ))
    ordinal = 1
    if body_text:
        paras = [p.strip() for p in re.split(r"\n{2,}", body_text) if p.strip()]
        for p in paras:
            result.units.append(ContentUnit(
                unit_type="email_body",
                ordinal=ordinal,
                text_content=p,
                section=subject,
                parent_ordinal=parent_ord,
            ))
            ordinal += 1
    for u in att_units:
        u.ordinal = ordinal
        u.parent_ordinal = parent_ord
        result.units.append(u)
        ordinal += 1
    result.tables.extend(att_tables)
    return result
