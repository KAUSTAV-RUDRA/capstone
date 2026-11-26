"""Forms for single-text analysis and batch CSV upload (CSRF on by default)."""
from __future__ import annotations

from django import forms

from .models import LANGUAGE_CHOICES
from .services import MIN_WORDS

MIN_WORDS_MESSAGE = ("Please enter at least 40 words. Any detector is unreliable on very short text "
                     "(150+ recommended).")


def read_upload_text(upload) -> str | None:
    """Decoded text of an uploaded .txt file (rewound afterwards); None if not decodable inline."""
    if not upload.name.lower().endswith(".txt"):
        return None
    try:
        data = upload.read()
        upload.seek(0)
        return data.decode("utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        return None


class AnalyseForm(forms.Form):
    """Single-submission form: paste text OR upload a txt/pdf/docx file."""

    text = forms.CharField(
        required=False,
        widget=forms.Textarea(attrs={"rows": 10, "class": "form-control",
                                     "placeholder": "Paste student text here..."}),
        label="Text",
    )
    file = forms.FileField(
        required=False,
        widget=forms.ClearableFileInput(attrs={"class": "form-control",
                                               "accept": ".txt,.pdf,.docx"}),
        label="or upload a file (.txt / .pdf / .docx)",
    )
    language = forms.ChoiceField(
        choices=LANGUAGE_CHOICES,
        initial="auto",
        widget=forms.Select(attrs={"class": "form-select"}),
        label="Language",
    )

    process_json = forms.CharField(required=False, widget=forms.HiddenInput)

    def clean(self) -> dict:
        cleaned = super().clean()
        upload = cleaned.get("file")
        if not cleaned.get("text") and not upload:
            raise forms.ValidationError("Provide some text or upload a file.")
        # Same minimum for typed/pasted text and for uploaded .txt files. Only .txt is decoded
        # inline (see views.analyse); other formats are checked once extracted there.
        if upload:
            text = read_upload_text(upload)
        else:
            text = cleaned.get("text") or ""
        if text is not None and len(text.split()) < MIN_WORDS:
            raise forms.ValidationError(MIN_WORDS_MESSAGE)
        return cleaned


class BatchUploadForm(forms.Form):
    """Batch form: upload a CSV of submissions."""

    csv_file = forms.FileField(
        widget=forms.ClearableFileInput(attrs={"class": "form-control",
                                               "accept": ".csv"}),
        label="CSV file",
    )
