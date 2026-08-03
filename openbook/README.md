# OpenBook

Upload a book in any format, pick any language, get back a faithfully typeset
PDF of the translation.

```
EPUB · PDF · DOCX · TXT · Markdown · HTML
                 ↓  parse into chapters, paragraphs, verse, quotes
            structure
                 ↓  survey pass → source language + locked terminology
            glossary
                 ↓  batched translation with surrounding context
          translated book
                 ↓  script detection, font matching, bidi shaping
              PDF  ·  EPUB-ready HTML  ·  Markdown  ·  plain text
```

## Why it produces a readable book, not a wall of machine translation

Most "translate this file" tools cut the text into fixed-size chunks and
translate each one blind. Names drift, pronouns lose their referents, chapter
headings become body text, and poetry comes out as prose. OpenBook does four
things differently:

- **Structure survives.** The file is parsed into a chapter/block model first.
  A heading stays a heading, verse keeps its line breaks, block quotes stay
  indented, and code is copied through untranslated.
- **Terminology is locked before translation starts.** A survey pass samples
  passages from across the whole book and produces a style sheet — source
  language, register, and the fixed rendering of every proper noun, invented
  word and recurring epithet. Every later request carries that sheet, so the
  same character has the same name in chapter 1 and chapter 40.
- **Every batch sees its neighbours.** Each request includes the source text
  immediately before and after it as read-only context, so pronouns, tense and
  register resolve correctly across the seams. Because the context comes from
  the *source*, batches stay independent and translate in parallel.
- **Nothing is silently dropped.** If a response comes back malformed the batch
  is re-requested, then split into one request per paragraph. Anything that
  still fails keeps its source text and is counted in the job report — you get
  a complete book and an honest number, never a hole.

The PDF is typeset, not dumped: title page, table of contents, running heads,
page numbers, real chapter openings. Scripts are detected from the translated
text and matched against fonts that actually contain the glyphs, so Japanese,
Greek, Devanagari and Thai come out as text rather than tofu. Arabic, Hebrew,
Persian and Urdu are shaped and reordered right-to-left.

## Install

```bash
cd openbook
uv venv && uv pip install -e ".[dev]"      # or: python -m venv .venv && pip install -e ".[dev]"
export ANTHROPIC_API_KEY=sk-ant-...
```

## Run the web app

```bash
openbook serve                    # http://127.0.0.1:8000
```

Drop a file on the page, type a language — anything, not just a dropdown entry —
and watch the progress bar. When it finishes you get the PDF plus Markdown,
HTML and plain-text versions of the same translation.

## Or use the command line

```bash
openbook translate dracula.epub --to Japanese -o dracula-ja.pdf
openbook translate report.docx --to "Brazilian Portuguese" --model claude-sonnet-5
openbook inspect mystery.pdf      # show what the parser found, translate nothing
openbook languages                # list the built-in languages
```

Useful flags: `--effort` (`low` … `max`), `--concurrency`, `--batch-chars`,
`--format pdf,md,html,txt`, `--font-dir` for extra fonts.

## Configuration

| Variable | Purpose | Default |
| --- | --- | --- |
| `ANTHROPIC_API_KEY` | API key for the translation engine | required |
| `OPENBOOK_MODEL` | Model id | `claude-opus-5` |
| `OPENBOOK_EFFORT` | Reasoning effort | `medium` |
| `OPENBOOK_CONCURRENCY` | Batches translated at once | `4` |
| `OPENBOOK_MAX_UPLOAD_MB` | Upload size limit | `40` |
| `OPENBOOK_WORK_DIR` | Where job artifacts are written | a temp dir |
| `OPENBOOK_FONT_DIR` | Extra fonts for the PDF renderer | unset |

`claude-opus-5` is the default because translation quality is the whole point;
`claude-sonnet-5` is roughly half the cost and noticeably faster if you are
drafting.

## Fonts

The renderer searches the system font directories plus `OPENBOOK_FONT_DIR`, and
picks a font by checking actual glyph coverage of the translated text — not by
guessing from the language name. Most Linux images already carry DejaVu (Latin,
Greek, Cyrillic), WenQuanYi or IPA Gothic (CJK) and FreeSerif (broad coverage
including Arabic and Hebrew). For the widest coverage, drop the Noto family into
a directory and point `OPENBOOK_FONT_DIR` at it. If no font covers the script,
the PDF still renders in the best available font and the job report says which
characters were at risk.

## Tests

```bash
pytest          # no network, no API key, no GPU
ruff check . && mypy
```

The engine sits behind a `ChatModel` protocol with a deterministic fake, so the
entire pipeline — parsing, glossary, batching, repair paths, PDF rendering and
the HTTP API — is covered without touching the network.

## Layout

```
src/openbook/
  models.py      chapter/block document model shared by every stage
  ingest/        epub, pdf, docx, text, markdown, html readers
  segment.py     batching and reassembly
  languages.py   language registry (free-form input still accepted)
  translate/     ports.py · anthropic_model.py · fake.py
                 prompts.py · glossary.py · parsing.py · pipeline.py
  render/        fonts.py · shaping.py · pdf.py · text.py
  jobs.py        job store and background runner
  web/           FastAPI app + single-page UI
  cli.py         openbook serve | translate | inspect | languages
```

## Limits worth knowing

- Scanned PDFs carry no text. OCR them first; OpenBook says so rather than
  producing an empty book.
- Translation cost scales with book length. A 100k-word novel is a large number
  of tokens — check `openbook inspect` for the character count first.
- Images and tables in the source are not carried into the PDF; OpenBook
  translates text and typesets text.

MIT licensed.
