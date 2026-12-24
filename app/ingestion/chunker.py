from app.ingestion.models import ChunkDraft, ChunkType, ParsedBlock


def estimate_tokens(text: str) -> int:
    """Fast heuristic (~4 chars/token for English text) without extra tokenizer deps."""
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, (len(stripped) + 3) // 4)


def _split_oversized_text(
    text: str,
    *,
    max_tokens: int,
    overlap_tokens: int,
) -> list[str]:
    """Split long prose on word boundaries with sliding overlap."""
    words = text.split()
    if not words:
        return []

    max_chars = max_tokens * 4
    overlap_chars = overlap_tokens * 4
    pieces: list[str] = []
    start = 0

    while start < len(words):
        end = start
        length = 0
        while end < len(words):
            word = words[end]
            projected = length + len(word) + (1 if end > start else 0)
            # Always consume at least one word so huge tokens cannot loop forever.
            if end > start and projected > max_chars:
                break
            length = projected
            end += 1

        pieces.append(" ".join(words[start:end]))
        if end >= len(words):
            break

        # Step backward to preserve boundary context without going past `start`.
        overlap_start = end
        overlap_len = 0
        while overlap_start > start + 1:
            candidate = words[overlap_start - 1]
            projected = overlap_len + len(candidate) + (1 if overlap_start < end else 0)
            if projected > overlap_chars:
                break
            overlap_len = projected
            overlap_start -= 1

        start = overlap_start

    return pieces


def chunk_blocks(
    blocks: list[ParsedBlock],
    *,
    max_tokens: int = 350,
    overlap_tokens: int = 50,
) -> list[ChunkDraft]:
    """Group adjacent prose safely while keeping financial tables intact."""
    if max_tokens < 10:
        raise ValueError("max_tokens must be at least 10.")
    if overlap_tokens < 0 or overlap_tokens >= max_tokens:
        raise ValueError("overlap_tokens must be >= 0 and < max_tokens.")

    chunks: list[ChunkDraft] = []
    buffer_texts: list[str] = []
    buffer_tokens = 0
    buffer_page: int | None = None
    buffer_section: str | None = None

    def flush_buffer() -> None:
        nonlocal buffer_texts, buffer_tokens, buffer_page, buffer_section
        if not buffer_texts or buffer_page is None:
            return
        combined = "\n\n".join(buffer_texts)
        chunks.append(
            ChunkDraft(
                chunk_index=len(chunks),
                page_number=buffer_page,
                chunk_type=ChunkType.TEXT,
                content=combined,
                token_count=estimate_tokens(combined),
                section=buffer_section,
            )
        )
        buffer_texts = []
        buffer_tokens = 0
        buffer_page = None
        buffer_section = None

    for block in blocks:
        content = block.content.strip()
        if not content:
            continue

        if block.chunk_type == ChunkType.TABLE:
            flush_buffer()
            chunks.append(
                ChunkDraft(
                    chunk_index=len(chunks),
                    page_number=block.page_number,
                    chunk_type=ChunkType.TABLE,
                    content=content,
                    token_count=estimate_tokens(content),
                    section=block.section,
                )
            )
            continue

        block_tokens = estimate_tokens(content)

        # Oversized single block gets split with overlap instead of merged.
        if block_tokens > max_tokens:
            flush_buffer()
            for piece in _split_oversized_text(
                content, max_tokens=max_tokens, overlap_tokens=overlap_tokens
            ):
                chunks.append(
                    ChunkDraft(
                        chunk_index=len(chunks),
                        page_number=block.page_number,
                        chunk_type=ChunkType.TEXT,
                        content=piece,
                        token_count=estimate_tokens(piece),
                        section=block.section,
                    )
                )
            continue

        same_context = (
            buffer_page == block.page_number and buffer_section == block.section
        )
        if buffer_texts and (
            not same_context or buffer_tokens + block_tokens > max_tokens
        ):
            flush_buffer()

        if buffer_page is None:
            buffer_page = block.page_number
            buffer_section = block.section
        buffer_texts.append(content)
        buffer_tokens += block_tokens

    flush_buffer()
    return chunks