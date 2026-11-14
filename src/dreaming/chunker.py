"""
Conversation Chunker - A→B Conversion

Transforms raw conversations (A) into semantic chunks (B) using LLM.
Extracts entities, key_facts, labels, and speaker metadata per chunk.
"""

import json

from dreaming.json_repair import only_objects, repair_json_escapes
from typing import List, Dict, Any, Optional
from datetime import datetime

from dreaming.models import BChunk, ChunkType


# Universal chunking prompt (works across languages).
# The model never copies the text: it numbers nothing and returns only line ranges, and the code cuts
# the original lines itself. Asking for "content: <original text>" made the reply as long as the input
# and, once it ran past a few thousand characters, unparseable (a raw control character or an unescaped
# quote part-way through; found 2026-11-11 on a 24k-character input, 46 chunks, valid JSON for only the
# first third).
CHUNKING_PROMPT = """You are a semantic analysis expert. Analyze the following conversation and break it into meaningful semantic chunks.

Each line below starts with its line number in square brackets. Refer to lines ONLY by those numbers.

CONVERSATION:
{conversation_text}

INSTRUCTIONS:
1. Identify natural semantic boundaries (topic shifts, speaker turns, logical breaks)
2. Each chunk is a range of consecutive lines, roughly 100-800 tokens
3. Ranges must be in order, must not overlap, and must cover the conversation from the first line to the last
4. Extract metadata for each chunk:
   - labels: List of topic tags (e.g., ["technical", "architecture", "billing"])
   - speaker: Who is speaking (user/assistant/system)
   - entities: Named entities mentioned (people, products, concepts, tools, organizations) — extract ALL named entities
   - summary: One-sentence summary of the chunk
   - key_facts: List of specific factual statements found in this chunk — one per entry (e.g., "Alice moved to Paris in 2020", "Bob is married with two children")

IMPORTANT:
- Do NOT copy the conversation text into your answer; give line numbers only
- Write labels, summary and key_facts in the language of the chunk (do not translate)
- Detect language per chunk: "zh", "en", "ja", etc.
- Extract as many entities as possible — do not omit named concepts
- Extract key_facts even if the chunk is short — every factual statement counts

OUTPUT FORMAT (JSON):
{{
  "chunks": [
    {{
      "start_line": <first line number of the chunk>,
      "end_line": <last line number of the chunk>,
      "language": "<detected language code>",
      "labels": ["<tag1>", "<tag2>"],
      "speaker": "<user|assistant|system>",
      "entities": ["<entity1>", "<entity2>"],
      "summary": "<one-sentence summary>",
      "key_facts": ["<specific factual statement>", "<another fact>"]
    }}
  ]
}}

Return ONLY valid JSON, no additional text."""


# JSON schema of the reply, for connections that can constrain their output to it.
CHUNK_SCHEMA = {
    "type": "object",
    "properties": {"chunks": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "start_line": {"type": "integer"}, "end_line": {"type": "integer"},
            "language": {"type": "string"}, "labels": {"type": "array", "items": {"type": "string"}},
            "speaker": {"type": "string"}, "entities": {"type": "array", "items": {"type": "string"}},
            "summary": {"type": "string"}, "key_facts": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["start_line", "end_line", "labels", "speaker", "entities", "summary", "key_facts"],
    }}},
    "required": ["chunks"],
}


def number_lines(text: str) -> List[str]:
    """The conversation's lines, in order. Line n of the prompt is element n-1 of this list."""
    return text.split("\n")


def numbered_text(lines: List[str]) -> str:
    return "\n".join(f"[{n}] {line}" for n, line in enumerate(lines, 1))


def resolve_line_ranges(chunks: List[Dict[str, Any]], lines: List[str]) -> List[Dict[str, Any]]:
    """Replace each chunk's start_line/end_line with the original text of those lines.

    A chunk that already carries "content" and no range (the older reply shape) is kept as is. A range
    that is missing, not a whole number, outside the text, backwards, or overlapping the previous chunk
    raises ValueError naming the chunk: guessing a range would store text the model never chose.
    Lines no chunk covers are not stored; the count is returned in the first chunk's "_uncovered_lines"
    only for logging by the caller."""
    resolved: List[Dict[str, Any]] = []
    previous_end = 0
    problems: List[str] = []
    for i, chunk in enumerate(chunks):
        if not isinstance(chunk, dict):
            continue
        if "start_line" not in chunk and "end_line" not in chunk:
            if isinstance(chunk.get("content"), str) and chunk["content"].strip():
                resolved.append(chunk)
                continue
            problems.append(f"chunk {i}: no line range and no content")
            continue
        start, end = chunk.get("start_line"), chunk.get("end_line")
        if isinstance(start, bool) or isinstance(end, bool) or not isinstance(start, int) or not isinstance(end, int):
            problems.append(f"chunk {i}: start_line/end_line must be whole numbers, got {start!r}/{end!r}")
        elif not (1 <= start <= end <= len(lines)):
            problems.append(f"chunk {i}: lines {start}-{end} are outside 1-{len(lines)}")
        elif start <= previous_end:
            problems.append(f"chunk {i}: lines {start}-{end} overlap the previous chunk (ends at {previous_end})")
        else:
            previous_end = end
            resolved.append({**{k: v for k, v in chunk.items() if k not in ("start_line", "end_line")},
                             "content": "\n".join(lines[start - 1:end]), "line_range": (start, end)})
    if problems:
        raise ValueError("chunking reply has invalid line ranges: " + "; ".join(problems[:5])
                         + (f" (+{len(problems) - 5} more)" if len(problems) > 5 else ""))
    return resolved


class ConversationChunker:
    """Chunks conversations into semantic pieces using LLM"""

    def __init__(
        self,
        llm_interface,
        quality_level: str = "basic",
        logger=None
    ):
        """
        Initialize chunker

        Args:
            llm_interface: LLM interface instance (any object with generate_response())
            quality_level: Target quality (basic/good/premium)
            logger: Optional logger instance
        """
        self.llm = llm_interface
        self.quality_level = quality_level
        self.logger = logger

    def _log(self, message: str, level: str = "info"):
        """Log message if logger available"""
        if self.logger:
            getattr(self.logger, level)(f"[Chunker] {message}")

    async def chunk_conversation(
        self,
        conversation_id: str,
        conversation_text: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> List[BChunk]:
        """
        Chunk a single conversation into B chunks using LLM

        Args:
            conversation_id: A chunk ID (parent)
            conversation_text: Full conversation content
            metadata: Optional metadata from A chunk

        Returns:
            List of B chunks
        """
        self._log(f"Chunking conversation {conversation_id} ({len(conversation_text)} chars)")

        lines = number_lines(conversation_text)
        prompt = CHUNKING_PROMPT.format(conversation_text=numbered_text(lines))
        if getattr(self.llm, "accepts_call_profile", False):
            response = self.llm.generate_response(query=prompt, context=None,
                                                  task_class="memory.dreaming.chunk", schema=CHUNK_SCHEMA)
        else:
            response = self.llm.generate_response(query=prompt, context=None)
        chunks_data = self._parse_llm_response(response)
        resolved = resolve_line_ranges(chunks_data.get("chunks", []), lines)
        covered = sum(c["line_range"][1] - c["line_range"][0] + 1 for c in resolved if "line_range" in c)
        if covered < len(lines):
            self._log(f"{len(lines) - covered} of {len(lines)} lines were not placed in any chunk", "warning")
        chunks_data = {"chunks": resolved}

        b_chunks = self._create_b_chunks(
            parent_id=conversation_id,
            chunks_data=chunks_data,
            original_text=conversation_text
        )

        self._log(f"Created {len(b_chunks)} B chunks")
        return b_chunks

    def _parse_llm_response(self, response: str) -> Dict[str, Any]:
        """Parse LLM JSON response with multi-pass fallbacks"""
        # First pass: clean obvious markdown wrappers.
        response_clean = response.strip()
        if response_clean.startswith("```json"):
            response_clean = response_clean[7:]
        if response_clean.startswith("```"):
            response_clean = response_clean[3:]
        if response_clean.endswith("```"):
            response_clean = response_clean[:-3]
        response_clean = response_clean.strip()
        response_clean = repair_json_escapes(response_clean)

        # Attempt strict parse first.
        try:
            parsed = json.loads(response_clean)
            normalized = self._normalize_chunk_payload(parsed)
            if normalized is not None:
                return normalized
        except Exception:
            pass

        # Second pass: extract the first JSON object from mixed prose output.
        extracted = self._extract_first_json_object(response_clean)
        if extracted is not None:
            return extracted

        # Third pass: use JSONDecoder raw_decode over all candidate positions.
        decoded = self._extract_json_with_raw_decode(response_clean)
        if decoded is not None:
            return decoded

        # Fourth pass: ask LLM to repair output into strict JSON.
        repaired = self._repair_json_with_llm(response_clean)
        if repaired is not None:
            return repaired

        raise ValueError("Failed to parse chunking response as JSON object after repair")

    def _extract_first_json_object(self, text: str) -> Optional[Dict[str, Any]]:
        """Extract first valid JSON object from free-form model output."""
        start = text.find("{")
        while start != -1:
            depth = 0
            in_string = False
            escape = False

            for i in range(start, len(text)):
                ch = text[i]

                if in_string:
                    if escape:
                        escape = False
                    elif ch == "\\":
                        escape = True
                    elif ch == '"':
                        in_string = False
                    continue

                if ch == '"':
                    in_string = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        candidate = text[start : i + 1]
                        try:
                            parsed = json.loads(candidate)
                            normalized = self._normalize_chunk_payload(parsed)
                            if normalized is not None:
                                return normalized
                        except Exception:
                            break

            start = text.find("{", start + 1)

        return None

    def _extract_json_with_raw_decode(self, text: str) -> Optional[Dict[str, Any]]:
        """Try json raw_decode at each JSON-like start char and normalize payload."""
        decoder = json.JSONDecoder()
        for i, ch in enumerate(text):
            if ch not in "{[":
                continue
            try:
                parsed, _end = decoder.raw_decode(text[i:])
                normalized = self._normalize_chunk_payload(parsed)
                if normalized is not None:
                    return normalized
            except Exception:
                continue
        return None

    def _normalize_chunk_payload(self, payload: Any) -> Optional[Dict[str, Any]]:
        """Normalize common model payload shapes into {"chunks":[...]}."""
        if isinstance(payload, dict):
            if only_objects(payload.get("chunks")):
                return payload
            data = payload.get("data")
            if isinstance(data, dict) and only_objects(data.get("chunks")):
                return {"chunks": data.get("chunks", [])}
            results = payload.get("results")
            if isinstance(results, dict) and only_objects(results.get("chunks")):
                return {"chunks": results.get("chunks", [])}
            if isinstance(payload.get("output"), dict) and only_objects(payload.get("output").get("chunks")):
                return {"chunks": payload.get("output").get("chunks", [])}
            if only_objects(payload.get("items")):
                return {"chunks": payload.get("items", [])}
            if only_objects(payload.get("segments")):
                return {"chunks": payload.get("segments", [])}
            if only_objects(payload.get("sections")):
                return {"chunks": payload.get("sections", [])}
        elif only_objects(payload):
            return {"chunks": payload}
        return None

    def _repair_json_with_llm(self, text: str) -> Optional[Dict[str, Any]]:
        """Ask LLM to repair malformed JSON output."""
        self._log("Attempting JSON repair via LLM", "info")
        repair_prompt = f"""The following text contains JSON data but is malformed. Extract the JSON data and return it as a clean JSON object with a 'chunks' key containing a list of chunk objects.

TEXT:
{text}

Return ONLY valid JSON:
{{
  "chunks": [
    {{
      "start_line": 1,
      "end_line": 1,
      "language": "...",
      "labels": [...],
      "speaker": "...",
      "entities": [...],
      "summary": "...",
      "key_facts": [...]
    }}
  ]
}}"""
        try:
            response = self.llm.generate_response(query=repair_prompt, context=None)
            parsed = json.loads(response.strip())
            normalized = self._normalize_chunk_payload(parsed)
            if normalized is not None:
                return normalized
        except Exception:
            pass
        return None

    def _create_b_chunks(
        self,
        parent_id: str,
        chunks_data: Dict[str, Any],
        original_text: str
    ) -> List[BChunk]:
        """Create BChunk objects from LLM output"""
        b_chunks = []
        chunks = chunks_data.get("chunks", [])

        llm_info = self._get_llm_info()

        for i, chunk_data in enumerate(chunks):
            if not isinstance(chunk_data, dict):
                continue
            chunk_id = f"b_{parent_id}_{i}"

            token_start = i * 400
            token_end = token_start + len(chunk_data.get("content", "").split())

            # Extract entities from the LLM output
            entities = chunk_data.get("entities", [])
            # Also extract entities from key_facts if entities is empty
            if not entities:
                key_facts = chunk_data.get("key_facts", [])
                for fact in key_facts:
                    # Extract named entities from facts (capitalized words, etc.)
                    fact_entities = self._extract_entities_from_text(fact)
                    entities.extend(fact_entities)

            # Extract key_facts as proper field
            key_facts = chunk_data.get("key_facts", [])
            if not isinstance(key_facts, list):
                key_facts = []

            b_chunk = BChunk(
                id=chunk_id,
                parent_id=parent_id,
                chunk_type=ChunkType.SEMANTIC,
                content=chunk_data.get("content", ""),
                labels=chunk_data.get("labels", []),
                speaker=chunk_data.get("speaker", "unknown"),
                entities=entities,
                key_facts=key_facts,
                confidence=0.9 if self.quality_level == "good" else 0.7,
                token_range=(token_start, token_end),
                position_in_parent=i / len(chunks) if chunks else 0.0,
                embedding=None,
                created_at=datetime.now()
            )

            # Set quality tracking fields
            b_chunk.quality_level = self.quality_level
            b_chunk.needs_upgrade = (self.quality_level == "basic")
            b_chunk.llm_used = llm_info.get("model")
            b_chunk.language = chunk_data.get("language", "unknown")

            b_chunks.append(b_chunk)

        return b_chunks

    def _get_llm_info(self) -> Dict[str, Any]:
        """Get current LLM provider info"""
        try:
            provider = getattr(self.llm, "active_interface_name", "unknown")
            active = getattr(self.llm, "active_interface", None)
            model = getattr(active, "model", "unknown") if active else "unknown"
            return {"provider": provider, "model": model}
        except Exception:
            pass
        return {"provider": "unknown", "model": "unknown"}

    def _extract_entities_from_text(self, text: str) -> List[str]:
        """Simple entity extraction from text using capitalized words and patterns"""
        entities = []
        # Extract capitalized words (potential named entities)
        words = text.split()
        for word in words:
            # Clean punctuation
            cleaned = word.strip(".,;:!?()[]{}\"'")
            if cleaned and len(cleaned) >= 2 and cleaned[0].isupper():
                entities.append(cleaned)

        # Remove duplicates while preserving order
        seen = set()
        unique = []
        for e in entities:
            if e not in seen:
                seen.add(e)
                unique.append(e)
        return unique
