"""Model-independent checks for document retrieval, citation validation and scoring."""

from io import BytesIO
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pgembed
import psycopg
import pymupdf
import pytest
from docx import Document
from google.genai import types
from pptx import Presentation
from pptx.util import Inches

from tutor import (
    CHOICE_LETTERS,
    EMBEDDING_SIZE,
    DocumentIndex,
    GeminiTutor,
    Lesson,
    Question,
    Quiz,
    StudySession,
    WorkedExample,
    read_document,
)


class KeywordEncoder:
    def encode(self, texts):
        vectors = np.zeros((len(texts), EMBEDDING_SIZE), dtype=np.float32)
        for row, text in enumerate(texts):
            vectors[row, int("binary" in text.casefold())] = 1
        return vectors


class FixtureTutor:
    def generate(self, instructions, payload, response_type, validate):
        source_id = payload["document_excerpts"][0]["id"]
        if response_type is Lesson:
            example = WorkedExample(
                scenario="Find 13 in a sorted list.",
                steps=["Compare with 9.", "Keep the right half."],
                takeaway="Comparisons discard half of the active range.",
                source_ids=[source_id],
            )
            result = Lesson(
                explanation="Binary search halves the active range.",
                source_ids=[source_id],
                worked_examples=[example, example],
                missing_context="",
            )
        else:
            questions = [
                Question(
                    kind="mcq",
                    prompt=f"Select the active range in scenario {number}.",
                    options=["Left", "Right", "Both", "Neither"],
                    answer="Right",
                    aliases=[],
                    feedback="The target is greater than the midpoint.",
                    source_id=source_id,
                )
                for number in range(3)
            ]
            questions.extend([
                Question(
                    kind="one_word",
                    prompt="How must the list be ordered?",
                    options=[],
                    answer="sorted",
                    aliases=["ordered"],
                    feedback="Each comparison assumes sorted data.",
                    source_id=source_id,
                ),
                Question(
                    kind="one_word",
                    prompt="What fraction of the active range remains?",
                    options=[],
                    answer=".5",
                    aliases=["0.5"],
                    feedback="Each comparison leaves roughly half of the active range.",
                    source_id=source_id,
                ),
            ])
            result = Quiz(questions=questions)
        validate(result)
        return result


def pdf_with_two_pages():
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((40, 40), "Sorting changes the order.")
        pdf.new_page().insert_text((40, 40), "Binary search halves the active range.")
        return pdf.tobytes()


def test_word_and_powerpoint_extract_text_and_tables():
    word = Document()
    word.add_paragraph("Binary search")
    table = word.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Input"
    table.cell(0, 1).text = "Sorted list"
    docx = BytesIO()
    word.save(docx)
    chunk, = read_document("notes.docx", docx.getvalue())
    assert chunk.text == "Binary search Input | Sorted list"
    assert chunk.location == "paragraph (body item 1) to table (body item 2)"

    deck = Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[6])
    slide.shapes.add_textbox(Inches(1), Inches(1), Inches(4), Inches(1)).text = "Binary search"
    table = slide.shapes.add_table(1, 2, Inches(1), Inches(2), Inches(4), Inches(1)).table
    table.cell(0, 0).text = "Input"
    table.cell(0, 1).text = "Sorted list"
    pptx = BytesIO()
    deck.save(pptx)
    chunk, = read_document("slides.pptx", pptx.getvalue())
    assert chunk.text == "Binary search Input | Sorted list"
    assert chunk.location == "slide 1"


def test_postgres_retrieval_and_viva_progression():
    with TemporaryDirectory() as directory:
        server = pgembed.get_server(directory)
        try:
            with psycopg.connect(server.get_uri(), autocommit=True) as connection:
                index = DocumentIndex(connection, KeywordEncoder())
                content = pdf_with_two_pages()
                document_id = index.index("search.pdf", content)
                assert index.index("search.pdf", content) == document_id
                passages = index.retrieve(document_id, "binary search")
                assert [passage.location for passage in passages] == ["page 2", "page 1"]
                assert index.retrieve("an unrelated document", "binary search") == []

                session = StudySession(FixtureTutor(), index, document_id, "Binary search")
                with pytest.raises(ValueError, match="Generate the lesson"):
                    session.start_viva("Easy")
                assert session.teach().source_ids == [passages[0].id]
                assert session.unlocked == ("Easy",)
                with pytest.raises(ValueError, match="Available levels"):
                    session.start_viva("Medium")

                for level, unlocked_after_pass in [
                    ("Easy", ("Easy", "Medium")),
                    ("Medium", ("Easy", "Medium", "Hard")),
                    ("Hard", ("Easy", "Medium", "Hard")),
                ]:
                    unlocked_before = session.unlocked
                    for one_word_answer, expected_score in [("", 3), ("  ORDERED!  ", 4)]:
                        questions = session.start_viva(level)
                        answers = [
                            CHOICE_LETTERS[options.index("Right")] for _, _, options in questions[:3]
                        ]
                        score, reviews = session.submit_viva([*answers, one_word_answer, "5"])
                        assert score == expected_score
                        assert not reviews[-1].correct
                        assert session.unlocked == (unlocked_before if score == 3 else unlocked_after_pass)
                assert session.passed == {"Easy", "Medium", "Hard"}
        finally:
            server.cleanup()


def test_external_background_uses_grounding_metadata(monkeypatch):
    response = types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(parts=[types.Part(text="Binary search divides a sorted range.")]),
                grounding_metadata=types.GroundingMetadata(
                    grounding_chunks=[
                        types.GroundingChunk(
                            web=types.GroundingChunkWeb(
                                title="Algorithms course", uri="https://example.edu/algorithms"
                            )
                        )
                    ],
                    grounding_supports=[types.GroundingSupport(grounding_chunk_indices=[0])],
                ),
            )
        ]
    )

    def generate_content(**request):
        assert request["contents"] == '{"topic": "Binary search"}'
        assert request["config"].tools[0].google_search is not None
        return response

    tutor = GeminiTutor(api_key="fixture", model="fixture")
    monkeypatch.setattr(tutor, "client", SimpleNamespace(models=SimpleNamespace(
        generate_content=generate_content
    )))
    background, references, suggestion = tutor.external_background("Binary search")
    assert background == "Binary search divides a sorted range."
    assert [reference.uri for reference in references] == ["https://example.edu/algorithms"]
    assert suggestion is None

    response.candidates[0].grounding_metadata.grounding_supports = []
    assert tutor.external_background("Binary search") == ("", [], None)
