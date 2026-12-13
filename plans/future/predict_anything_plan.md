# Predict anything plan: a Use it panel driven by the data, not by the dataset's name

The owner, 2026-12-13: the UI and UX still aren't quite up to scratch. The Predict stage is good: train on MNIST
and you get a drawing box to test whether it can read digits. But it relies on a lot of hard-coded, directed
predict setups. What happens to Predict when I upload something non-standard?

This plan answers that question (section 1), then makes Predict work from a description of the model's inputs
that is recorded at training time, so an upload gets as good a Predict view as MNIST does.

It works alongside [dashboard_uplift_plan.md](dashboard_uplift_plan.md). That plan turns Predict into the **Use
it** panel of a model and keeps "everything it does now". This plan decides what Use it does for data the
dashboard has never seen. Neither depends on the other, but if D1.1 (splitting `app.js` into modules) has landed,
build this in the `predict` module.

Read the "q gotchas" in [../completed/improvemet_plan.md](../completed/improvemet_plan.md) first.

**How to use this file:** the same as the other plans.
- Tick an item only when its check passes and `q tests/run.q` passes.
- The browser check `node tests/ui/check.js` must pass after every stage that changes the page.
- Add a dated line to the Progress log.
- Commit each finished stage to main. Don't push without asking.

**Current status (2026-12-13):** design only, not started. Open questions U-Q1 to U-Q4 (section 4) need the
owner's answers before U1.

---

## 1. What happens today when the data is non-standard

From reading `app/dashboard.q` (`.dash.schema`, `.dash.api.predict`, `.dash.api.example`, `.dash.api.load`),
`app/ui/app.js` (the Predict section) and `src/data.q` (table encoding), 2026-12-13.

**How the Predict view is chosen.** `.dash.schema` picks one of five kinds, by guessing:

| Kind | Chosen when | What the page shows |
|---|---|---|
| `table` | the data has a table encoding (every CSV upload not used as a series) | one field per input column, ranges, a pasted-CSV batch box |
| `series` | the data is windowed (an upload used as a series, eurusd, seasonal) | a box of recent values and a chart |
| `image` | the model has **exactly 784 inputs** | the 28 × 28 drawing pad |
| `points` | the model has exactly 2 inputs | two fields and the clickable decision map |
| `numbers` | anything else | one field per input, named "input 1", "input 2", … |

Names, class labels and the sentence about what the model learned come from hand-written dictionaries keyed by
dataset name (`.dash.classNames`, `.dash.inputNames`, `.dash.purpose`). Uploads fall back to their column names,
which is reasonable.

**So for an upload:**

1. **A CSV table works,** and the view is decent: a form built from the columns, with training ranges. This is the
   one non-standard path that's properly supported.
2. **Images can't be uploaded at all.** Upload is CSV text only. A CSV of pixel columns becomes a `table` with
   hundreds of form fields: no picture, no pad, no way to drop in an image file.
3. **The image kind is a guess from the input count.** Any non-table model with 784 inputs gets an MNIST pad;
   a 32 × 32 or colour image model gets `numbers`, with 1,024 or 3,072 fields.
4. **The pad always does MNIST's preprocessing:** crop to the drawing, scale into 20 × 20, centre by mass. That
   matches MNIST but not Fashion-MNIST, whose items fill the frame, so drawn clothing is fed to the model in a
   shape it never trained on. The preprocessing isn't recorded anywhere; it's baked into `padToInputs`.
5. **Odd values are handled silently, and the user isn't told:**
   - a category the model never saw encodes as all zeros (`.qs.data.encodeCol`);
   - a missing number becomes the training mean;
   - in the batch box, text in a number column turns into `NaN`, then `null`, then the mean;
   - the "outside what the model saw" warning only covers number fields in the single-row form: not the batch
     box, not categories, not series, not images.
6. **Different column names are a dead end.** The batch box stops at "Missing columns: …"; there's no way to say
   "my `sqft` is your `area`". Through `app/serve.q`, a missing column is a raw q error.
7. **Confidence can mislead.** A softmax answer is "97% sure" even for a scribble or a row unlike anything in
   training. Nothing measures how unfamiliar an input is.
8. **Models trained outside the dashboard get the weakest view.** A model saved by `app/train.q` has no schema, so
   loading it gives a plain fallback. That fallback also marks every model with a table encoding as regression,
   even when its target is a category (`.dash.api.load`).
9. **Examples need the session's data.** "Try a validation example" only works for models trained in this
   session.

**In short:** a CSV table upload gets a working form, and everything else falls to a list of numbered fields.
None of the paths tells you when the input is unlike the training data or has been quietly changed.

## 2. The design

### 2.1 An input spec, recorded at training time

Replace the guessed `kind` with an **input spec**: a description of what goes into the model, made when the data
is loaded and saved with the model. Predict is drawn from the spec alone. The built-in datasets stop being
special cases and simply ship a good spec.

A spec is a list of **input groups**, each covering some of the model's input columns:

| Group type | Holds | Predict draws |
|---|---|---|
| `number` | name, training mean, sd, min, max, quantiles | a field, or a slider over the training range, with a small histogram |
| `category` | name, levels with counts | a select, plus "other / not seen" shown honestly |
| `image` | height, width, channels, value range, preprocessing steps | a pad sized to the image, file drop, and a "what the model sees" preview |
| `series` | name, lags, horizon, scaling | recent values, file drop of a column, a chart |
| `vector` | length, names if any | paste a row; a heat strip; offered as an image if the length is a square |

Plus the **output spec**: classes with names, or a target with units, and the horizon for forecasts.

Rules:
- **The spec lives in the library** (`src/`, for example `.qs.data.spec`), so `app/train.q`, `app/serve.q` and the
  dashboard all make and read the same thing. It's saved in the `.qsm` file.
- **Preprocessing is data, not code.** An image group lists its steps, for example
  `` `crop`fit20`centreMass `` for MNIST and nothing for Fashion-MNIST. The page and `serve.q` apply exactly
  those steps. A test runs a validation image through the steps and checks it comes back unchanged, which proves
  training and prediction agree.
- **Guessing stays, but only as a suggestion at upload time.** "784 numeric columns named `p0` to `p783`: is this a
  28 × 28 image?" The user confirms it, and the answer goes in the spec.

### 2.2 Getting non-standard data in

- **Images from files.** Drop a zip of images in class-named folders (`cat/`, `dog/`), or a CSV of pixel columns
  with the shape stated. The page decodes, greys or keeps colour, and resizes in the browser with canvas, then
  sends the pixels; q never parses image formats. Size is capped (see U-Q2).
- **A table with different column names** at predict time gets a **column matcher**: columns are matched
  automatically by name (ignoring case and punctuation) and then by type, the rest are picked from a list, and the
  match is remembered per model.
- **A series from a file:** drop a CSV and pick the column; the last `lags` values are used.

### 2.3 Saying what happened to the input

Every prediction, single or batch, comes back with **notes**, and the page shows them beside the answer:
- "`city` = *Lyon* wasn't in training: treated as no city";
- "`age` was empty: used the training average, 39.5";
- "`area` = 900 is outside training (40 to 200)";
- "`rooms` = *three* isn't a number: treated as empty";
- "3 extra columns ignored: …".

Batch results get a notes column, and a summary line ("12 of 400 rows had something filled in or out of range").
The notes are made in q, beside the encoding, so `serve.q` returns them too.

### 2.4 How familiar is this input?

A **familiarity score** next to every answer, separate from the model's confidence:
- Compare the encoded input with the training inputs: the distance to its nearest training rows, as a percentile
  of the validation rows' own nearest distances. Pure q, on a stored sample of up to a few thousand training rows.
- Show it in words: "typical", "unusual (further than 95% of validation rows)", "unlike anything it trained on
  (further than 99.9%)". When it's unfamiliar, the confidence is shown greyed, with a line explaining why.
- **Show the nearest training examples**: the closest digits or rows, with their true answers. For images this is
  the best explanation there is: "it says 7, and these are the 7s it thinks your drawing looks like".

### 2.5 Exploring an answer

Once the inputs are general, a few views make Predict a place to play, not just a form:
- **What if:** for a table, move one input across its training range and see the prediction as a line, with the
  current value marked.
- **Which part mattered:** for images, cover patches and show how much the answer drops, as an overlay.
- **Batch results drawn:** predicted against any input column; for classes, how many of each.

## 3. Decisions

| # | Decision | Why |
|---|---|---|
| U-D1 | **Predict is drawn from the input spec only.** No view is chosen by dataset name or input count. The dictionaries in `dashboard.q` become the built-ins' specs. | An upload must get the same treatment as a built-in, or "non-standard" stays second class. |
| U-D2 | **The spec and the notes live in the library**, not the dashboard. | `serve.q` and `train.q` need them too, and q tests can check them without a browser. |
| U-D3 | **Nothing is filled in, dropped or clipped silently.** Every change to an input produces a note. | The owner's question is exactly what happens to odd input; the answer should be on screen every time. |
| U-D4 | **Familiarity is separate from confidence**, and both are shown. | A softmax probability says nothing about whether the input is like the training data. |
| U-D5 | **Images are decoded in the browser;** q receives numbers. | Keeps q free of image formats and keeps the page dependency-free (D-D1 of the dashboard plan). |
| U-D6 | **Old models still load:** a `.qsm` without a spec gets one built from its encoding or input count, marked "guessed", which the user can correct and save. | Saved models shouldn't break. |

## 4. Open questions for the owner

1. **U-Q1, which input types beyond tables, series and images?** Text (bag of words), audio clips, or none for
   now. *Recommended:* none for now; the spec allows adding them later.
2. **U-Q2, image upload limits.** A cap on size and count for an uploaded image set, for example 20,000 images at up
   to 64 × 64. *Recommended:* that, with a clear message above it.
3. **U-Q3, familiarity sample size.** How many training rows to keep with a saved model for familiarity and
   nearest examples. More is better but makes `.qsm` files bigger. *Recommended:* 2,000, configurable, 0 to turn
   it off.
4. **U-Q4, order against the dashboard uplift.** Start this before the uplift, or fold it in as part of the "Use it"
   panel? *Recommended:* U1 and U2 first, since they're library work and fix silent behaviour now; U3 onward after
   D0, so the new views are built once in the new look.

## 5. Stages

### U0 — Show the current behaviour

- [ ] **U0.1 Browser-check scenarios for the cases in section 1:** an unseen category, an empty number, text in a
  number column, out of range in the batch box, a pixel-column CSV, a Fashion-MNIST drawing, a `train.q` model
  loaded in the dashboard. Record what each does today, as screenshots in the Progress log.
  *Accept:* the scenarios run and are recorded; none is "fixed" yet.
- [ ] **U0.2 Fix the loaded-model task bug:** a loaded model with a categorical target is marked `classes`.
  *Accept:* a q test loads a saved iris model and gets `classes`.

### U1 — The input spec (library)

- [ ] **U1.1 `.qs.data.spec`:** builds the spec from loaded data: tables (number and category groups with stats),
  windowed series, and an explicit image group when shape is given. Saved in `.qsm` by `.qs.save`, read by
  `.qs.load`. *Accept:* q tests for each group type, and a save/load round trip.
- [ ] **U1.2 Built-ins get specs:** the dashboard dictionaries move into the specs. MNIST's image group lists the
  MNIST steps, Fashion-MNIST's lists none.
  *Accept:* the round-trip test: a validation image put through its steps comes back unchanged, for both.
- [ ] **U1.3 Old models:** a spec guessed from the encoding or input count, marked guessed (U-D6).
  *Accept:* every `.qsm` in `models/` loads with a spec.

### U2 — Notes on every prediction (library, then page)

- [ ] **U2.1 `.qs.data.encodeNotes`:** encodes rows and returns per-row notes: unseen level, filled-in value, out of
  range, not a number, missing or extra column. Missing columns are filled with notes instead of a q error.
  *Accept:* a q test per note type; encoded values identical to `.qs.data.encodeX` for clean rows.
- [ ] **U2.2 Predict returns notes** in `dashboard.q` and `serve.q`'s `predictTable`. The page shows them beside the
  answer and as a batch column with a summary line. The browser's own range warning is removed in favour of them.
  *Accept:* the U0.1 scenarios now show the right note each.
- [ ] **U2.3 Column matcher** for the batch box and file drop.
  *Accept:* a CSV with renamed and reordered columns predicts after matching, and the match is remembered.

### U3 — Predict drawn from the spec (page)

- [ ] **U3.1 One renderer per group type** (section 2.1), and a model's view is the list of its groups. The
  `kind` switch in `renderPredictForm` is gone.
  *Accept:* every built-in looks at least as good as now in the browser-check screenshots; a pixel-column upload
  confirmed as 28 × 28 gets a pad.
- [ ] **U3.2 The image group:** a pad sized to the spec, file drop and paste of an image, and the "what the model
  sees" preview after the spec's steps. Colour images keep colour.
- [ ] **U3.3 Upload-time suggestions:** square pixel counts suggest an image, a date column suggests a series, a
  low-cardinality last column suggests a class target. Each is confirmed by the user and written into the spec.

### U4 — Images in

- [ ] **U4.1 Image set upload:** a zip of class-named folders or a pixel CSV, decoded and resized in the browser,
  sent in chunks, capped per U-Q2. *Accept:* a small folder of drawn shapes uploads, trains and predicts from a
  dropped file.

### U5 — Familiarity and nearest examples

- [ ] **U5.1 `.qs.familiar`:** a stored sample of training inputs, nearest-neighbour distances, and the percentile
  against validation (U-Q3). *Accept:* q tests: a validation row scores typical; a far-out row and random noise
  score unfamiliar.
- [ ] **U5.2 On the page:** the familiarity line by every answer, confidence greyed when unfamiliar, and the nearest
  training examples with their answers.
  *Accept:* a scribble on the MNIST pad is called unfamiliar; a validation digit isn't.

### U6 — Exploring an answer

- [ ] **U6.1 What if** curves for table inputs.
- [ ] **U6.2 Occlusion overlay** for image answers.
- [ ] **U6.3 Batch results drawn** (section 2.5).

## Progress log

- 2026-12-13: Plan written after reading the Predict code paths, in answer to the owner's question about
  non-standard uploads. Not started; U-Q1 to U-Q4 open.
