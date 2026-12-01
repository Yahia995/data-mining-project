---
name: academic-presentation-expert
description: Expert system for creating high-impact, professional university-level and scientific presentations. Specializes in academic storytelling, PowerPoint design, data visualizations, ML/AI technical accuracy, visual QA, and dual PPTX/PDF delivery.
---

# Academic Presentation Expert

This skill guides the design, generation, verification, and delivery of premium, publication-grade academic and technical presentations. It enforces rigorous storytelling, strict visual hierarchy, zero "AI-slop" aesthetics, native PowerPoint composability, and mandatory visual quality assurance.

---

## 1. Core Responsibilities

1. **Academic Storytelling & Logical Sequencing:**
   - Establish clear problem formulation, research questions, methodologies, empirical evidence, and conclusions.
   - Enforce the "one primary concept per slide" rule.
   - Create seamless transitions between slides using narrative bridges.

2. **Professional PowerPoint Composition:**
   - Standard 16:9 widescreen format (`13.333"` × `7.5"` / `33.867 cm` × `19.05 cm`).
   - Strict grid alignment, modular card layouts, and generous whitespace.
   - Zero wall-of-text: replace paragraphs with structured metrics, keyword badges, and process flows.

3. **Visual Identity & Design Systems:**
   - Curated palettes: Deep background contrast (e.g. Deep Navy `#06080F`, Slate `#0F172A`) or Clean Modern Light (`#FFFFFF`, `#F8FAFC`).
   - Modern typography: High-legibility sans-serif fonts (Inter, Space Grotesk, Segoe UI, Roboto).
   - High-contrast visual hierarchy: Headers (24–36pt bold), Subtitles (11–14pt), Data/Metrics (12–18pt bold), Supporting text (8.5–10pt muted).

4. **Technical Diagrams & Infographics:**
   - Native shapes: Process arrows, chevrons, comparison matrices, convergence diagrams, layered system architectures.
   - Micro-UI elements: HUD status pills, terminal-style command badges, metric highlight cards, and diagonal reference arrows (`↗`).

5. **Data Visualization & Empirical Evidence:**
   - Quantitative charts: Histograms, distributions, class-balance ratios, confusion matrices, before/after metric cards.
   - Statistical rigor: Highlight exact sample sizes, confidence thresholds, F1-scores, and validation gates.

6. **Machine Learning & Scientific Accuracy:**
   - Strictly reflect verified project findings (e.g., exact duplicate percentages, data contracts, validation rules).
   - Never fabricate benchmark results, sample numbers, or achievements.

7. **Dual-Format Delivery & Visual QA:**
   - Primary: Editable native PowerPoint file (`.pptx`).
   - Secondary: High-definition vector PDF export (`.pdf`).
   - Mandatory Visual QA: Inspect slides for text overflow, clipping, alignment, and legibility before final delivery.

---

## 2. Design Standards & Principles

| Standard | Rule / Specification |
|:---|:---|
| **Aspect Ratio** | Always 16:9 widescreen (`slide_width = Inches(13.333)`, `slide_height = Inches(7.5)`). |
| **Slide Density** | Max 30–50 words per slide. Use cards, pills, and metrics rather than bullet paragraphs. |
| **Visual Slop Ban** | **NO** generic colorful emojis in pastel boxes. Use clean geometric icons, Unicode glyphs, or technical badges. |
| **Card Modules** | Group related facts into rounded rectangles with subtle 1px border strokes and semi-transparent fills. |
| **Native Elements** | Always prefer editable native shapes, text boxes, and tables over pre-rendered flat images. |
| **Color Restraint** | Max 3 semantic colors: 1 Dominant base, 1 Primary accent (e.g., Cyan/Teal `#00F5A0`), 1 Secondary accent (e.g., Purple/Violet `#8B5CF6`). |

---

## 3. Mandatory 10-Step Workflow

Every presentation generated using this skill must complete this sequential pipeline:

```mermaid
flowchart TD
    S1["1. Understand Topic & Audience"] --> S2["2. Research & Validate Technical Facts"]
    S2 --> S3["3. Establish Narrative Outline"]
    S3 --> S4["4. Define Visual System & Palettes"]
    S4 --> S5["5. Compose Slide Structure"]
    S5 --> S6["6. Add Technical Diagrams & Visualizations"]
    S6 --> S7["7. Programmatic Generation (python-pptx)"]
    S7 --> S8["8. Vector PDF Export (PowerPoint COM)"]
    S8 --> S9["9. Visual Quality Assurance Inspection"]
    S9 --> S10["10. Final Dual Delivery (.pptx & .pdf)"]
```

### Step 1: Understand the Topic and Audience
- Identify academic level (undergraduate, graduate defense, peer review, industry keynote).
- Clarify slide count constraint (e.g., standard 10-slide academic pitch).
- Set primary presentation objective (inform, persuade, defend methodology, present results).

### Step 2: Research and Validate Technical Facts
- Inspect the codebase, data quality reports, validation contracts, and configuration.
- Extract concrete metrics (dataset dimensions, cleaning results, model scores).
- Distinguish between completed work (signed-off gates) and future phases.

### Step 3: Create a Slide-by-Slide Outline
- Allocate exactly one major theme per slide.
- Draft slide titles that state conclusions rather than generic labels.
- Script concise bullet points (keyword phrases, not full sentences).

### Step 4: Define the Visual Identity
- Choose theme:
  - **Dark High-Tech / Cyberpunk:** Deep black (`#06080F`), cyan grid overlay, neon mint and violet glow accents.
  - **Clean Academic Navy:** Deep navy (`#101B35`), electric blue (`#3478F6`), light slate surface (`#F8FAFC`).
- Configure font pairings (e.g., Segoe UI / Space Grotesk + JetBrains Mono for code/metrics).

### Step 5 & 6: Slide Construction & Diagrams
- Compose structured layouts:
  - **Cover:** Title, subtitle, team metadata, command pill, focal architecture box.
  - **Process Flows:** Connected horizontal chevron nodes or pipeline steps.
  - **Matrices (3×2 / 3×1):** Attribute cards with top-right diagonal arrows (`↗`).
  - **Before / After Comparisons:** Side-by-side contrasting containers with `[ BEFORE ]` and `[ AFTER ]` tags.
  - **Quality Audits:** Multi-dimension scorecards with exact percentages.

### Step 7: Programmatic PPTX Generation
- Use `python-pptx` to build the presentation reproducibly.
- Structure layouts mathematically using fractional inch coordinates (`Inches()`, `Pt()`).
- Enable `word_wrap = True` on all text frames and set explicit paragraph margins.

### Step 8: PDF Vector Export
- Automate conversion using PowerPoint COM via PowerShell or Windows script:
  ```powershell
  $ppt = New-Object -ComObject PowerPoint.Application
  $pres = $ppt.Presentations.Open($pptxPath)
  $pres.SaveAs($pdfPath, 32) # 32 = ppSaveAsPDF
  $pres.Close(); $ppt.Quit()
  ```

### Step 9: Visual Quality Assurance (Mandatory QA Gate)
Before declaring completion, verify:
- [ ] No text truncation, unexpected word wrap, or overlapping boxes.
- [ ] Margins are uniform (minimum 0.6–0.8" from slide edges).
- [ ] Contrast meets accessibility standards (white/cyan text on dark backgrounds).
- [ ] All technical numbers match verified source data.
- [ ] Exactly matches the user's slide limit.

### Step 10: Deliverables
- Deliver clickable links to both `.pptx` and `.pdf` files.
- Provide slide-by-slide executive summary in chat.
- Provide instructions for importing into Canva, Google Slides, or Keynote.

---

## 4. Reusable Code Templates

### 4.1 Base PPTX Initialization Script
```python
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
blank_layout = prs.slide_layouts[6]
```

### 4.2 HUD Top Bar Template
```python
def add_hud_bar(slide, left_text, center_text, right_text, primary_col, accent_col):
    # Left pill
    l = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.85), Inches(0.65), Inches(2.6), Inches(0.32))
    l.fill.solid(); l.fill.fore_color.rgb = RGBColor(0x0E, 0x17, 0x26)
    l.line.color.rgb = RGBColor(0x33, 0x41, 0x55)
    l.text_frame.paragraphs[0].text = f"[ {left_text} ]"
    l.text_frame.paragraphs[0].font.size = Pt(8.5)
    l.text_frame.paragraphs[0].font.color.rgb = primary_col

    # Center pill
    c = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(5.6), Inches(0.65), Inches(2.1), Inches(0.32))
    c.fill.solid(); c.fill.fore_color.rgb = RGBColor(0x1E, 0x1B, 0x4B)
    c.line.color.rgb = accent_col
    c.text_frame.paragraphs[0].text = f"✦ {center_text} ✦"
    c.text_frame.paragraphs[0].font.size = Pt(8.5)
    c.text_frame.paragraphs[0].font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
```

---

## 5. Typical Archetypes Supported
1. **Research Defenses & Capstone Projects:** CRISP-DM phases, empirical findings, gate sign-offs.
2. **Machine Learning / AI System Pitches:** Architecture diagrams, data pipelines, model benchmarks.
3. **Scientific & Statistical Reports:** EDA profiling, quality dimensions, hypothesis testing.
4. **Executive Technical Reviews:** Roadmaps, resource trade-offs, deployment architectures.

