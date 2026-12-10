import json
import os
import unittest
from html import unescape
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import patch

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from streamlit.testing.v1 import AppTest

from rag import InputError, ModelAnswer, NO_EVIDENCE, extract_passages, overlap_score


def fixture_pdf(*pages):
    writer = PdfWriter()
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    for line in pages:
        page = writer.add_blank_page(width=500, height=200)
        if not line:
            continue
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})
        })
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 10 150 Td ({line}) Tj ET".encode("ascii"))
        page[NameObject("/Contents")] = writer._add_object(stream)
    buffer = BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


class FakeGeminiModels:
    def __init__(self):
        self.calls = []

    def embed_content(self, *, contents, **kwargs):
        self.calls.append(("embed", contents))
        embeddings = []
        for passage in contents:
            relevant = any(word in passage.lower() for word in ("recall", "remember"))
            values = [1, 0] if relevant else [0, 1]
            embeddings.append(SimpleNamespace(values=values + [0] * 766))
        return SimpleNamespace(embeddings=embeddings)

    def generate_content(self, *, contents, **kwargs):
        prompt = json.loads(contents)
        self.calls.append(("generate", prompt))
        if prompt["question"] == "What is the capital of Japan?":
            parsed = ModelAnswer(answer="", source_ids=[])
        elif prompt["question"] == "Which source?":
            parsed = ModelAnswer(answer="Unverified", source_ids=["P999"])
        else:
            parsed = ModelAnswer(
                answer="Review at increasing intervals. <b>Plain text</b>",
                source_ids=[prompt["passages"][0]["id"]],
            )
        return SimpleNamespace(parsed=parsed)


class PdfAppTest(unittest.TestCase):
    def test_extract_pages_and_classroom_word_overlap(self):
        pdf = fixture_pdf("Chapter 1: Review", "", "Recall improves with review.")
        passages, pages, blank = extract_passages(pdf)
        self.assertEqual((pages, blank), (3, 1))
        self.assertEqual((passages[1].page, passages[1].chapter), (3, "Chapter 1: Review"))
        self.assertEqual(overlap_score({"recall", "review"}, {"review", "intervals"}), 1)
        with self.assertRaisesRegex(InputError, "OCR"):
            extract_passages(fixture_pdf(""))
        with self.assertRaisesRegex(InputError, "does not look like a PDF"):
            extract_passages(b"wrong file")

    def test_upload_index_question_and_replace(self):
        pdf = fixture_pdf("Chapter 1: Python", "Chapter 2: Recall improves with review.",
                          "Classifiers predict labels.", "RAG retrieves passages.",
                          "Embeddings represent text.")
        models = FakeGeminiModels()
        app = AppTest.from_file("../app.py")
        with patch.dict(os.environ, {"GEMINI_API_KEY": "offline-test-key"}):
            with patch("google.genai.Client") as client:
                client.return_value.__enter__.return_value.models = models

                app.run()
                self.assertFalse(app.exception)
                self.assertTrue(app.text_area[0].disabled)
                app.file_uploader[0].upload("notes.pdf", pdf, "application/pdf").run()

                next(button for button in app.button if button.label == "Index document").click().run()
                self.assertFalse(app.exception)
                self.assertFalse(app.text_area[0].disabled)
                self.assertEqual(len(models.calls), 1)

                app.text_area[0].set_value("  ")
                next(button for button in app.button if button.label == "Ask").click().run()
                self.assertIn("between 1 and", app.warning[0].value)
                self.assertEqual(len(models.calls), 1)

                app.text_area[0].set_value("How can I remember for longer?")
                next(button for button in app.button if button.label == "Ask").click().run()
                self.assertFalse(app.exception)
                self.assertEqual(app.expander[0].label, "Page 2 · P2")
                self.assertTrue(any("&lt;b&gt;" in element.value for element in app.get("html")))
                prompt = models.calls[-1][1]
                self.assertEqual(len(prompt["passages"]), 4)
                self.assertEqual(prompt["passages"][0]["page"], 2)

                for question in ("What is the capital of Japan?", "Which source?"):
                    app.text_area[0].set_value(question)
                    next(button for button in app.button if button.label == "Ask").click().run()
                    self.assertTrue(any(NO_EVIDENCE in unescape(element.value) for element in app.get("html")))
                    self.assertEqual(len(app.expander), 1)  # Retrieval preview only.

                app.file_uploader[0].set_value(
                    ("new.pdf", fixture_pdf("A different document."), "application/pdf")
                ).run()
                self.assertFalse(app.exception)
                self.assertTrue(app.text_area[0].disabled)
                self.assertEqual(len(app.expander), 0)


if __name__ == "__main__":
    unittest.main()
