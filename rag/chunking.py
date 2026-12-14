"""Splits documents into chunks. Each chunk keeps its own text and a copy of the document's metadata."""
from dataclasses import dataclass

from rag.loader import Doc


@dataclass
class Chunk:
    id: str            # "<doc id>#<number>", e.g. "of-210-city#2"
    doc_id: str
    text: str          # the original text, exactly as it will be shown to the model
    meta: dict


def chunk_fixed(doc: Doc, size: int = 350, overlap: int = 50) -> list[Chunk]:
    """Baseline: cut every `size` characters, with `overlap` characters repeated between neighbours."""
    chunks = []
    step = size - overlap
    for start in range(0, max(len(doc.text), 1), step):
        piece = doc.text[start:start + size]
        if piece.strip():
            chunks.append(Chunk(f"{doc.id}#{len(chunks)}", doc.id, piece, dict(doc.meta)))
        if start + size >= len(doc.text):
            break
    return chunks


def chunk_by_headings(doc: Doc) -> list[Chunk]:
    """TODO (step 2): one chunk per "## " section.

    - Every chunk starts with a heading path line: "<document title> › <section heading>".
      The text before the first "## " goes in a chunk whose path line is just the title.
    - Skip the "# " title line itself (the path line already carries the title).
    - Keep each section whole, so a table stays together with its header row.
    - Copy the document metadata and add meta["section"] = the section heading.
    - Ids: f"{doc.id}#{n}", numbered from 0.
    """
    
    chunks = []

    def add_chunk(section, lines):
        body = "\n".join(lines).strip()
        if not body:
            return
        if section is None:
            path = doc.title
        else:
            path = f"{doc.title} › {section}"
        meta = dict(doc.meta)
        meta["section"] = section or ""
        chunk_id = f"{doc.id}#{len(chunks)}"
        chunks.append(Chunk(chunk_id, doc.id, f"{path}\n{body}", meta))

    section = None
    lines = []
    for line in doc.text.splitlines():
        if line.startswith("## "):
            add_chunk(section, lines)
            section = line[3:].strip()
            lines = []
        elif line.startswith("# "):
            continue
        else:
            lines.append(line)

    add_chunk(section, lines)
    return chunks
