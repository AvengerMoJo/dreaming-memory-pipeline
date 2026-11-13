import json
import pytest

from dreaming.chunker import ConversationChunker, number_lines, numbered_text, resolve_line_ranges


class FakeLLM:
    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    def generate_response(self, query, context=None):
        self.prompts.append(query)
        return self.reply


TEXT = "[user] hello\n[assistant] hi there\n[user] bill me\n[assistant] done"


def test_prompt_numbers_lines_and_reply_is_cut_from_original():
    reply = json.dumps({"chunks": [
        {"start_line": 1, "end_line": 2, "labels": ["greeting"], "speaker": "user", "entities": [], "key_facts": ["x"], "language": "en"},
        {"start_line": 3, "end_line": 4, "labels": ["billing"], "speaker": "user", "entities": [], "key_facts": [], "language": "en"}]})
    llm = FakeLLM(reply)
    import asyncio
    chunks = asyncio.run(ConversationChunker(llm).chunk_conversation("c1", TEXT))
    assert "[1] [user] hello" in llm.prompts[0] and "[4] [assistant] done" in llm.prompts[0]
    assert [c.content for c in chunks] == ["[user] hello\n[assistant] hi there", "[user] bill me\n[assistant] done"]


def test_reply_does_not_need_the_text_so_long_input_gives_short_reply_shape():
    lines = [f"line {i} " + "x" * 200 for i in range(300)]
    reply = json.dumps({"chunks": [{"start_line": 1, "end_line": 300, "labels": [], "speaker": "user"}]})
    out = resolve_line_ranges(json.loads(reply)["chunks"], lines)
    assert out[0]["content"] == "\n".join(lines) and len(reply) < 200


@pytest.mark.parametrize("bad", [
    {"start_line": 0, "end_line": 2}, {"start_line": 3, "end_line": 2}, {"start_line": 1, "end_line": 99},
    {"start_line": "1", "end_line": 2}, {"start_line": True, "end_line": 2}, {"labels": []}])
def test_invalid_range_fails_loudly(bad):
    with pytest.raises(ValueError, match="invalid line ranges"):
        resolve_line_ranges([bad], number_lines(TEXT))


def test_overlap_fails_loudly():
    with pytest.raises(ValueError, match="overlap"):
        resolve_line_ranges([{"start_line": 1, "end_line": 3}, {"start_line": 3, "end_line": 4}], number_lines(TEXT))


def test_older_content_shape_still_accepted():
    out = resolve_line_ranges([{"content": "kept as given", "labels": []}], number_lines(TEXT))
    assert out[0]["content"] == "kept as given"
