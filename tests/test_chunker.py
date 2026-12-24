import pytest

from app.ingestion.chunker import chunk_blocks
from app.ingestion.models import ChunkType, ParsedBlock


def test_table_block_stays_isolated_and_intact() -> None:
    table_md = "| Metric | FY26 | FY25 |\n| --- | --- | --- |\n| Revenue | 100 | 90 |"
    blocks = [
        ParsedBlock(page_number=4, chunk_type=ChunkType.TEXT, content="Intro."),
        ParsedBlock(page_number=4, chunk_type=ChunkType.TABLE, content=table_md),
        ParsedBlock(page_number=4, chunk_type=ChunkType.TEXT, content="Footnote."),
    ]
    chunks = chunk_blocks(blocks, max_tokens=350, overlap_tokens=50)
    assert len(chunks) == 3
    assert chunks[1].chunk_type == ChunkType.TABLE
    assert chunks[1].content == table_md
    assert [c.chunk_index for c in chunks] == [0, 1, 2]


def test_small_text_blocks_same_page_and_section_merge() -> None:
    blocks = [
        ParsedBlock(
            page_number=2,
            chunk_type=ChunkType.TEXT,
            section="Overview",
            content="First sentence.",
        ),
        ParsedBlock(
            page_number=2,
            chunk_type=ChunkType.TEXT,
            section="Overview",
            content="Second sentence.",
        ),
    ]
    chunks = chunk_blocks(blocks, max_tokens=350, overlap_tokens=50)
    assert len(chunks) == 1
    assert "First sentence." in chunks[0].content
    assert "Second sentence." in chunks[0].content


def test_text_blocks_on_different_pages_do_not_merge() -> None:
    blocks = [
        ParsedBlock(page_number=2, chunk_type=ChunkType.TEXT, content="Page two."),
        ParsedBlock(page_number=3, chunk_type=ChunkType.TEXT, content="Page three."),
    ]
    chunks = chunk_blocks(blocks, max_tokens=350, overlap_tokens=50)
    assert len(chunks) == 2
    assert chunks[0].page_number == 2
    assert chunks[1].page_number == 3


def test_oversized_text_block_splits_with_overlap() -> None:
    long_text = " ".join(f"word{i}" for i in range(120))
    blocks = [
        ParsedBlock(page_number=7, chunk_type=ChunkType.TEXT, content=long_text),
    ]
    chunks = chunk_blocks(blocks, max_tokens=40, overlap_tokens=10)
    assert len(chunks) > 2
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    # Last word of chunk 0 should reappear near the start of chunk 1.
    last_word_first = chunks[0].content.split()[-1]
    assert last_word_first in chunks[1].content.split()


def test_invalid_overlap_raises_value_error() -> None:
    with pytest.raises(ValueError, match="overlap_tokens"):
        chunk_blocks([], max_tokens=50, overlap_tokens=50)