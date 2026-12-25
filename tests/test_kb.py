"""Help-center articles are chunked without losing text."""
from app.kb import chunk_markdown


def test_sections_become_chunks():
    chunks = chunk_markdown("returns", "# Returns\n\n## Return window\nWithin 30 days.\n\n## Opened coffee\nNot returnable.\n")
    assert [c.id for c in chunks] == ["returns#return-window", "returns#opened-coffee"]
    assert chunks[0].label == "Returns > Return window" and chunks[1].text == "Not returnable."


def test_intro_and_section_less_articles_are_kept():
    chunks = chunk_markdown("gift", "# Gift cards\n\nWe sell e-gift cards from $10.\n\n## Expiry\nThey never expire.\n")
    assert [c.section for c in chunks] == ["Overview", "Expiry"]
    assert "$10" in chunks[0].text and "Gift cards" not in chunks[0].text
    only = chunk_markdown("hours", "# Opening hours\n\nThe roastery is open 8 to 4 on weekdays.\n")
    assert len(only) == 1 and only[0].id == "hours#overview" and "8 to 4" in only[0].text


def test_repeated_and_empty_headings():
    chunks = chunk_markdown("faq", "# FAQ\n## Shipping\nA.\n## Shipping\nB.\n## Empty\n\n## !!!\nC.\n")
    assert [c.id for c in chunks] == ["faq#shipping", "faq#shipping-2", "faq#section"]



def test_missing_help_center_folder_is_reported(tmp_path, capsys):
    import pytest

    from app.kb import KnowledgeBase

    with pytest.raises(FileNotFoundError, match="HELP_CENTER_DIR"):
        KnowledgeBase(tmp_path / "typo")
    kb = KnowledgeBase(tmp_path)
    assert kb.chunks == [] and kb.search("shipping") == []
    assert "no help-center sections" in capsys.readouterr().out
