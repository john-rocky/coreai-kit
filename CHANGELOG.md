# Changelog

All notable changes to CoreAIKit are documented here. The project follows
[Semantic Versioning](https://semver.org) — pre-1.0, minor versions may change API,
patch versions never do. See [`docs/STABILITY.md`](docs/STABILITY.md) for the full
policy.

## [Unreleased]

## [0.8.1] — 2026-12-19

A patch, for packages that also use swift-huggingface 1.x. The models, the catalog and the public
API are those of 0.8.0.

### Changed

- **swift-huggingface 1.x is allowed.** The requirement is `"0.11.0"..<"2.0.0"` (was
  `from: "0.11.0"`, which stops before 1.0.0), so one package can depend on CoreAIKit and on
  swift-huggingface 1.x. Built and tested against 1.0.2 (with and without the `Xet` trait) and
  0.11.0 to 0.13.0. With 1.x, swift-transformers resolves to 1.3.5 or later. (#84, @mattt)
- **CoreAIKit transfers model files over HTTP itself.** With swift-huggingface 1.0.1 and later,
  `downloadFile` resumes an interrupted file only through its cache, which CoreAIKit does not use, so
  each retry would start again from the first byte. Retries within one download now ask for the
  remaining bytes on every allowed version, when the server supports it. With the `Xet` trait on,
  swift-huggingface still makes the first attempt at each file; if that attempt is interrupted with
  1.0.1 or later, the first retry starts from the beginning. (#84)

## [0.8.0] — 2026-11-14

Thirteen catalog models join (67 → 80): six decision models on five new kinds, zero-shot text
classification, LFM3 1.7B with tool calling, MiniCPM-V 4.7 1B, Fun-ASR-Nano, Audio8-TTS, 8-speaker
diarization and quantile forecasting. Chats on a hybrid model resume from a checkpoint instead of
prefilling the whole conversation again. VibeVoice, VoxCPM, VoxCPM2 and Unlimited-OCR stop at the end
of their KV cache, and a graph compiled for one iPhone is picked only on that iPhone. This is a minor
release: some code written for 0.7.3 needs an edit, listed under Changed. A package that depends on
`from: "0.7.3"` gets 0.8.0 the next time its packages are updated (`swift package update`, or Update
to Latest Package Versions in Xcode); one that depends on `exact: "0.7.3"` stays on 0.7.3 until that
line changes. Built and gated on macOS 27.0 (26A428) and Xcode 27 (27A266a).

### Changed

- **What code written for 0.7.3 may need.**
  - `VibeVoicePaths.inBundleDir(_:glueDir:voicesDir:embedTokens:)` now throws when the folder holds
    only graphs compiled for other devices (under Fixed): call it with `try`.
  - A `switch` without `default` over `CatalogEntry.Kind`, `Decision.Format`, `VisionError`,
    `KitBundleError`, `VibeVoiceError` or `VoxCPMError`: each has new cases (the kinds and
    `jointHead` under Added, the errors under Fixed). Add a `default`.
  - A reference to one of the five functions below by its 0.7.3 full name, without a call (for
    example `let make = SpeakerSegment.init(speaker:startFrame:endFrame:)`), no longer compiles: each
    gained parameters with default values, so its full name changed. Wrap it in a closure instead
    (`let make = { SpeakerSegment(speaker: $0, startFrame: $1, endFrame: $2) }`). A direct call that
    leaves the new parameters out builds as before.
    - `SpeakerSegment.init(speaker:startFrame:endFrame:)` gained `frameSec`.
    - `KitDiarizer.segments(from:bridgeFrames:)` gained `frameSec`.
    - `CatalogEntry.init(…)` gained `assets`.
    - `CatalogEntry.Variant.init(path:sizeMB:)` gained `engine` and `architectures`.
    - `VLArchitecture.init(…)` gained `ropeShiftFrameTail` and `assistantPrefix`.

### Added

- **Chats on a hybrid model resume from a checkpoint** — on Qwen3.5, LFM2.5, LFM3 and Granite 4 the
  recurrent state cannot be cut back, so every `ChatSession` turn and every `KitLanguageModel` call used to
  re-prefill the whole conversation. Both now ask the engine to checkpoint the state at the end of the prompt's
  last finished message (`InferenceOptions.checkpointAfter`, just past the last turn-end token such as
  `<|im_end|>`; the engine saves it while it prefills, without a call of its own, on the chunk grid of a
  chunked `prefill`). The next turn rewinds to the checkpoint, or keeps everything when it extends the previous
  prompt, and prefills only what follows. On an M4 Max (2026-10-30), turn 2 of a conversation about a
  1,584-token document on LFM3-1.7B: 837.8 ms to the first token with the history re-prefilled, 38.6 ms from
  the checkpoint; replies identical in both ways on LFM3-1.7B, Qwen3.5-0.8B and LFM2.5-1.2B. On an iPhone 17 Pro,
  Qwen3.5-0.8B: 19.8 → 3.2 s on a 484-token conversation, replies identical. A first turn costs nothing
  measurable. A template that rewrites the earlier history, and the sequential engine, re-prefill as before.
- **coreai-models pinned to `0.2.9-zoo`** (was `0.2.8-zoo`) for the checkpoint above. It also brings the padded
  last chunk: a bundle whose metadata declares that its `prefill` function takes a padded chunk
  (`"prefill_pad_tail": true`) feeds what is left of a prompt after its full chunks as one call instead of up
  to 63 single steps (LFM3-1.7B, 1,000-token prompt: 0.692 → 0.500 s to the first token on an M4 Max). All
  lockfiles follow.
- **Tool calling for LFM3** — `KitLanguageModel` declares `.toolCalling` for a bundle whose vocab carries LFM3's
  `<function=` / `<parameter=` tokens and renders the tool turns the way LFM3's chat template does (`<tools>` lines
  in `json.dumps` form, XML `<tool_call>` calls, `<tool_response>` results, reasoning replayed inside the tool loop),
  then parses the model's XML calls with values typed by the tool's schema. The render equals transformers'
  `apply_chat_template` string and ids on 30 conversations; LFM2.5 bundles still take no tools.
- **Streams that start inside a thinking block** — when a rendered prompt ends with an open thinking marker
  (LFM3's template with thinking on ends `<think>`), `ChatSession` and `KitLanguageModel` parse the reply as
  thinking until the close marker, so the reasoning no longer reaches the answer text. A prompt that ends anywhere
  else parses as before.
- **LFM3 1.7B** — catalog id `lfm3-1.7b` (`kind: chat`, macOS), the zoo's int8 bundle on the pipelined engine: it
  thinks by default and calls tools through `LFM3ToolDialect`.
- **An engine hint per platform** — a catalog variant may name its own `engine` (`CatalogEntry.Variant.engine`), which
  wins over the entry's on that platform (`CatalogEntry.resolvedEngine`); `ChatSession(catalog:)`, `TypedDecisions` and
  `KitTextNormalizer` load with it. `lfm3-1.7b` gains an iPhone variant on the static-shape engine: the Neural Engine
  form, compiled per iPhone generation into the repo's `ios-<arch>/` (`ios-h19p/` for the iPhone 18 Pro at this upload;
  no `ios/`). A kit without the key reads the entry's `engine` ("pipelined", the Mac bundle's).
- **Which iPhones have a bundle, before the download** — an `ios` variant in a repo with no `ios/` lists the
  architectures it has an `ios-<arch>/` for (`CatalogEntry.Variant.architectures`; `lfm3-1.7b` lists `h19p`).
  `CatalogEntry.unavailableReason` reads it, and the architecture of a path inside an `ios-<arch>/` folder, against
  the device's (`AIModel.deviceArchitectureName`): nil when the phone has a bundle, the Mac, or a phone Core AI does
  not name, else a sentence for a picker. `ModelCatalog.entry(forID:)`, which every `catalog:` initializer rides,
  throws `unsupportedDevice` with it before any download. A kit without the key ignores it.
- **`ChatSession.Configuration.enableThinking`** — renders `enable_thinking` into the bundle's chat template
  (`nil`, the default, leaves the template's own default); `false` gives LFM3 and the Qwen3 family their thinking-off
  prompt, so the response budget goes to the answer. On a template that does not read the variable (LFM2.5 2.6B,
  Nanbeige4.1 3B), `false` closes an empty think block after the generation prompt instead.
- **MiniCPM-V 4.7 1B** — catalog id `minicpm-v-4.7-1b` (`kind: vlm`), loaded by `KitVisionModel` through the new
  `VLModelID.miniCPMV47` / `VLArchitecture.miniCPMV47`: OpenBMB's 4.6 vision tower (448 px, 64 image tokens) in front
  of a decoder that places the image on a canvas (M-RoPE over T, H and W) with an untied head, answering with
  thinking off. The prompt is the reference processor's — `<image_id>0</image_id><image>`, the 64 pads, `</image>` —
  and two new `VLArchitecture` fields, both defaulting to the old behaviour, carry the rest: `ropeShiftFrameTail`
  (`</image>` and the newline after it sit on the canvas, so the rope shift starts after them) and `assistantPrefix`
  (the empty think block the chat template writes at the start of every assistant turn). The int8hu decoder and the
  int8lin tower are the pair the zoo gated on an iPhone 18 Pro (iOS 27.2): 98.0 tok/s decode and 68.2 ms per image
  in its bench.
- **Timestral-209M** — catalog id `timestral-209m` (the new `kind: quantileForecasting`), driven by the new
  `KitTimestralForecaster` and the op `CoreAI.forecastQuantiles(_:horizon:options:)`: a number series in, `horizon`
  steps of 21 quantiles (0.01 to 0.99) out, as a `QuantileForecast` with `median` and `quantile(_:)`. By default
  each graph runs where its form computes right: the form that is fp16 throughout (`fp16p7-qkv4-tanh-conv`) on the
  Neural Engine, the other forms on the GPU. Asking for any other unit for the fp16-throughout form throws
  `KitTimestralForecasterError.wrongComputeUnits`, and an output at fp16's limit throws `.saturatedOutput`, instead
  of returning a forecast. Download: 1,214 MB on macOS and on iOS; license `LicenseRef-Timestral-Modified-MIT`. The
  kind is new: a kit built before it decodes the entry as `unknown` and leaves it out of `available(_:)`. `Examples/Forecast` runs TimesFM
  2.5 or Timestral-209M on pasted numbers or a CSV file for a horizon you choose, and its CLI takes the same inputs.
- **Examples/TextClassify** — your own messages, sorted into categories you name. Paste them (one a line, or blocks
  separated by a blank line), import a .txt, .md or .csv file (UTF-8; anything else is refused with the reason), or
  take the sample inbox; at most 2,000 messages. Name 2 to 12 categories in place of the eight support intents.
  Every message still gets an urgency and a sentiment from the same forward, and By category lists each category
  with its most urgent messages first. On a Mac, the download, the load and a sort hold a user-initiated activity,
  so App Nap no longer slows a download in a background window to 0.1–0.2 MB/s. Measured 2026-10-10: 100 pasted
  messages at 30.0 to 31.0 ms median each on an M4 Max and 38.4 to 38.6 ms on an iPhone 18 Pro, every message with
  the same three answers as the sample inbox.
- **Examples/Week** — your own week planned on one tap: every event is one `decider-0.8b` decision (what it
  needs before it, seven options), and the events that need something are gathered under Before your week, in
  time order. The week comes from your calendar (this week, read only: nothing is ever written to a calendar),
  from pasted lines (`Mon 11:00 Title · Place · Notes: …`, or a `week-cli dump --out` JSON file; unreadable
  lines are counted and skipped, at most 200 events), or from a seeded sample week of fictional events. Add
  reminders asks for Reminders access only when pressed. `week-cli run` gives the same loop and JSON on a Mac
  and gives the app's 20 answers back, event by event. Measured on an M4 Max (macOS 27.0, 2026-10-09): 20
  events in 12.90 to 13.01 s, 627 to 651 ms median per event.
- **d1-3B** — catalog id `d1-3b` (the new `kind: tokenDecision`, `format: optionRows`), driven by the new `KitD1Decider`
  (`Sources/CoreAIKit/D1/`): Liquid AI's decision model from LFM2.5-VL-3B (LFM Open License v1.0; a SigLIP2 vision tower
  and the LFM2 hybrid decoder). A state (text or JSON), pictures and typed questions (noul, choice, score) go in; every
  option of every question comes back with a probability; nothing is generated. Each question is its own row in the
  provider's chat form; the decoder (no vocabulary head, a static 64 tokens a call from zeroed states) returns the hidden
  state at every position, and the host reads the row's last one against the tied embedding rows of each option's tokens
  (`head/option_rows`, 2,134 ids) in float64, each option's highest logit, a softmax over the options. A picture is
  capped at one megapixel, cut into the processor's crops and read by the vision tower once per crop. The host is the
  model zoo's `apps/D1` library (e36ad15) with every numeric path unchanged: across its eleven files only names
  (prefixed `D13B`; the zoo's `D1Decider` is `D13BPipeline`), access, `@available(macOS 27, iOS 27, *)`, the Intel-Mac
  guard on the three files that hold Float16 and a provenance line differ, and undoing those gives the zoo's files back
  byte for byte. Its readout's products go through the BLAS calls NumPy makes, in a new C target, `CoreAIKitD1BLAS`
  (defines only, no unsafe flags; the zoo's `D1BLAS` with its function named `coreaikit_d13b_matvec`). Two decoders,
  one contract: 5,598 MB for the Mac (fp16) and 3,740 MB for the iPhone (MLP linears int8 per block of 32); the vision
  tower (854 MB), named in a new `assets.tower` field that a kit built before it ignores, downloads when a request
  carries a picture. An iPhone app needs `com.apple.developer.kernel.increased-memory-limit` (without it the
  decoder does not load; the kit cannot add it). A row holds at most 4,032 tokens and a request's pictures at most 2,816
  image tokens, refused before any graph call in the provider's words. The kind is new: kits 0.1.0–0.7.3 decode an
  unknown kind as `unknown` and leave the entry out of `available(_:)`; the bundle's metadata says `kind:
  decision-backbone` with no `decision.head`, which `TypedDecisions` cannot read, and `TypedDecisions` refuses it by its
  kind before downloading anything (so `CoreAI.decide` and `CoreAI.systemOne` do too). `systemone serve`, `systemone
  mcp` and `SystemOne.backend(catalog:)` load `KitD1Decider` for the kind (`configuration.sharePrefix` reaches it), and so
  do `decide-cli ask` (`--image`) and `serve` (`--bundle <decoder> [--tower <tower>]`). `prepare(state:)` and
  `decide(prepared:questionsJSON:)` answer later questions on a kept state; `readout(requestJSON:images:shared:)` gives
  each row's ids, hidden digest, logits and p and the provider's response. `D13BTests` (the catalog entry and the
  `assets.tower` field, the refusals before a download, the request in the provider's form, the option order, 24 rows'
  text and readout against the Python reference without files; with a tokenizer, the zoo's 393 fixture rows against
  host.py; with the bundles, 28 questions — 16 records of text and 2 pictures — bit for bit against the Python
  reference's run of the same bundle, the shared prefix, a prepared state, the wire and the five refusals, measured on an
  M4 Max: 28 of 28 rows and 18 of 18 responses). On the wire, instructions, levels and descriptions given as JSON values
  read as their JSON text, the kit's rule for every model (the provider's code takes text only;
  `readout(requestJSON:)` refuses them as it does). `systemone serve --model d1-3b` passes `conformance/check.py` (22
  requests and the three routes).
- **d1-omni-600M** — catalog id `d1-omni-600m` (the new `kind: omniDecision`, `format: markerScores`), driven by the new
  `KitD1OmniDecider` (`Sources/CoreAIKit/D1Omni/`): Liquid AI's decision model (LFM Open License v1.0; an
  LFM2.5-Encoder-350M trunk with a typed decision head, a SigLIP2 vision tower and a FastConformer audio tower). A state
  (text or JSON) with images or one 16 kHz clip, and typed questions (noul, choice, score) go in; every option of every
  question comes back with a probability; nothing is generated. Each question is its own row in the publisher's form, a
  `<|mask|>` marker before each option, read from one forward pass of a static fp16 decision graph at the smallest of
  seven lengths (64 to 4,096 positions) that holds the row, behind the prefix rows of the vision graph (one call per
  image crop) or the audio graph (5 / 10 / 20 / 30 s buckets). The host is the model zoo's `apps/D1Omni` library
  (f9e0e09) with every numeric path unchanged: across its twelve files only names (prefixed `D1`; the zoo's `D1Omni` is
  `D1OmniPipeline`), access, `@available(macOS 27, iOS 27, *)` and a provenance line differ, and a request's state is
  tokenized once for all its questions. 6,458 MB, the same `.aimodel`s on macOS and iOS: the platform folder's twelve
  bundles download whole on first use, each its own download, so an iPhone takes the JIT `ios/` graphs and never the
  repo's `ios-h19p/` AOT set (which has no L4096); a graph loads the first time a row or a medium needs it. The kind is
  new: kits 0.1.0–0.7.3 decode an unknown kind as `unknown` and leave the entry out of `available(_:)` (each tag's
  `ModelCatalog.swift`, read); the bundle's metadata says `decision.head = "encoder"`, so `decision` would put it in
  front of laya's encoder path, which cannot read its rows. `TypedDecisions` refuses it by its kind before downloading
  anything. `/v1/systemone` gains `audio` (one clip: a data URL, base64, or a file path, which `SystemOneServer` reads
  only on 127.0.0.1); a request with `audio` may leave `state` out, and every backend but `KitD1OmniDecider` refuses
  it with a 422 that names the model. `systemone serve`, `systemone mcp` (the `decide` tool's schema gains `audio`) and
  `SystemOne.backend(catalog:)` load `KitD1OmniDecider` for the kind, and so do `decide-cli ask` (`--image`, `--audio`)
  and `serve` (`--bundle` takes the repo's `macos/` folder). `D1OmniTests` (the catalog entry, the refusals, the wire's
  `audio`, the request in the publisher's form, the readout of 38 fixture rows against the publisher's response text;
  with the repo's `tokenizer/` and `reference/`, the zoo's 360 public rows token for token; with the bundles, 14
  requests — 20 text rows at 64 to 4,096 positions, 3 images, 3 clips — bit for bit against the zoo's Swift host,
  measured on an M4 Max: 38 of 38 rows and 14 of 14 responses).
- **Kev-0.8B and Kev-4B** — catalog ids `kev-0.8b` and `kev-4b` (the new `kind: rowDecision`, `format: pointerHead`),
  driven by the new `KitKevDecider` (`Sources/CoreAIKit/Kev/`): Jared Palmer's decision models, a rank-16 LoRA adapter
  and a pointer head on Qwen3.5-0.8B-Base and Qwen3.5-4B-Base (Apache-2.0). A state (text or JSON) and typed questions
  (noul, choice, score) go in, and every option of every question comes back with a probability; nothing is generated.
  Each question is its own row: the state, then the question and its options between the author's delimiter tokens. The
  host is the model zoo's `apps/Kev` library (9e06b5a) with every numeric path unchanged: the author's rendering and row
  form, the decoder (fp16, no vocabulary head, a static 128 tokens per call, each Gated DeltaNet recurrence in an fp32
  Metal kernel) returning the hidden state at every position, and the author's pointer head on the host in float64 at
  the author's temperature, each p rounded to float32 once. The shared prefix is on by default: a request's state runs
  its whole 128-token calls once, and on this graph every row's hidden state equals the direct run's bit for bit.
  `prepare(state:)` and `decide(prepared:questionsJSON:)` answer later questions on a kept state. A choice lists up to 255
  options; a row holds at most 3,968 tokens. 1,520 MB for Kev-0.8B, the same `.aimodel` on macOS and iOS (the zoo gated
  it on an iPhone 18 Pro; the kit has not run on a phone), and 8,431 MB for Kev-4B, macOS only. The first load specializes
  the graph: 3.3 s for 0.8B, 16.6 s and a 15.55 GB runtime cache entry for 4B in the zoo's runs. The kind is new: kits
  0.1.0–0.7.3 decode `rowDecision` as `unknown` and leave both entries out of `available(_:)` (each tag's own catalog
  code, compiled and run on this catalog.json); `decision` would list them in a shipped kit's `systemone models`, and
  loading one there would download the bundle for a `TypedDecisions` that cannot read it. `TypedDecisions` refuses them by
  their kind before downloading anything. `KitKevDecider` refuses a bundle whose graph takes a dynamic query length
  (measured in the zoo and not shipped: its memory grows). `systemone serve`, `systemone mcp` and
  `SystemOne.backend(catalog:)` load `KitKevDecider` for the kind, and so do `decide-cli ask`, `serve` and `parity`.
  `CoreAI.decide` and `CoreAI.systemOne` load through `TypedDecisions`, so they refuse Kev by its kind.
  On an M4 Max through `decide-cli parity`, downloaded from the catalog pin, on the zoo fixture's 155 records that carry
  their text (186 questions): the author's row ids on every question, the argmax equal to the author's fp32 read-out on
  every question with a top-2 margin above 0.02 (Kev-0.8B 181/181, near-ties 4/5; Kev-4B 182/182, near-ties 3/4), max
  |Δp| 0.0124 and 0.0153, and the hidden rows and p bit-equal to the zoo's Swift host's run of the same bundle on all 186
  questions of each model, the answers on all 155 records (Kev-0.8B with the shared prefix on and off, Kev-4B on).
  `systemone serve --model kev-0.8b` passes `conformance/check.py` (22 requests and the three routes); a request with
  `images` gets a 422. `KevTests` (the catalog entries, the request in the author's form, the refusals; with
  `KIT_KEV_GATE=1` / `KIT_KEV_GATE_4B=1`, 10 Kev-0.8B and 3 Kev-4B records bit for bit against the zoo's Swift host,
  direct and shared).
- **clef-flash** — catalog id `clef-flash` (the new `kind: jointDecision`, `format: jointHead`), driven by the new
  `KitClefDecider` (`Sources/CoreAIKit/ClefFlash/`): Cloudflare's decision model from Qwen3.5-9B (Apache-2.0). Every
  question of a request (noul, choice, score) is read in one pass by its joint schema head, with the state as text or
  JSON and at most one image, and every option gets a probability; nothing is generated. The host is the model zoo's
  `apps/ClefFlash` library (5ef2247) with every numeric path unchanged: the request rendered as the author's
  `encode_record()` (canonical JSON, each piece tokenized alone), the image resized by Pillow's own integer bicubic to a
  fixed grid (`g448` by default, 196 image tokens; `g256`, 64) and read by that grid's tower, the decoder (fp16, no
  vocabulary head, 64 tokens per call) returning the hidden state at every position, the head graph over span means, the
  last token and each option's rows of a 2.03 GB fp16 lm_head table on the host, and a float32 softmax per question at
  temperature 1. Up to 16 questions and 128 options a request. 18,178 MB: the decoder, the head and the table; a tower
  (909 MB `g256`, 912 MB `g448`) downloads the first time an image asks for its grid. macOS only (the decoder alone is
  15.9 GB); the zoo measured a first load that specializes the decoder in 56 s into 31.8 GB of the runtime's cache, and
  4.5 s from that cache. The entry names the head, the table and the towers in a new `assets` field, which a kit built
  before it ignores. Its kind is the new `jointDecision` (a kit built before it decodes the entry as `unknown` and
  leaves it out of `available(_:)`; `decision` would list it in a shipped kit's `systemone models`, and loading it
  there would download the 15.9 GB decoder for a `TypedDecisions` that cannot read it). `TypedDecisions` refuses it by
  its kind, and a `decision` entry that says `jointHead` by its format, before downloading anything. `/v1/systemone`
  gains `images` (one image: a data URL, base64, or a file path, which `SystemOneServer` reads only on 127.0.0.1) and
  `grid`. `systemone serve --model clef-flash` and the MCP server load it through the new `SystemOne.backend(catalog:)`;
  `decide-cli ask` and `decide-cli serve` load `KitClefDecider` when the entry's kind is `jointDecision`. A backend that
  reads no images answers an image request with a 422 that names it.
  On an M4 Max through `decide-cli parity`, downloaded from the catalog pin: 240 of the zoo fixture's runs (200 on its
  186 records, 40 on the 30 held out; its 14 `native` runs, at the processor's own grid, have no tower here — the zoo's
  gate fed 13 of them the author's image rows, `photo_01`'s 1,200 image rows being more than the decoder's 1,024-row
  buffer), ids and spans equal to the author's on every run, the argmax equal to the author's fp32 read-out on every
  question with a top-2 margin above 0.02 (352/352 and 186/186; near-ties 3/3 and 2/2), max |Δp| 0.0122 and 0.0082, and
  logits, probabilities, the decoder's hidden rows and the responses bit-equal to the zoo's Swift run of the same files
  on all 240. `systemone serve --model clef-flash` passes `conformance/check.py` (22 requests and the three routes), and
  the fixture's receipt sent in `images`, as a data URL and as a path, answers with the zoo Swift run's probabilities to
  the wire's four decimals (14/14 values). `ClefFlashTests` (the catalog entry, the wire, the request in the author's
  form; with `KIT_CLEFFLASH_GATE=1`, twelve fixture runs bit for bit against the zoo's Swift run).
- **decider-2b-vision** — catalog id `decider-2b-vision` (the new `kind: visionDecision`), driven by the new
  `KitVisionDecider` (`Sources/CoreAIKit/DeciderVision/`) and `CoreAI.decide(image:_:_:grid:options:)` (one question,
  a dictionary or an array): typed decisions about an image — Mapika's decider transplanted into Qwen3.5-2B's
  vision-language model (Apache-2.0). Choice, score and noul questions about an image and a state, every question of a
  call read in one pass at its own answer slot, up to 10 options. The host is the model zoo's `apps/DeciderVision`
  library: the image resized in Pillow's pass order to a fixed grid (`g256`, 64 image tokens; `g448`, 196), a vision
  tower per grid (fp16 weights, fp32 math) and a two-function decoder (int8 with three fp16 layers; S = 1 `main`, S = 16
  `prefill`) with the tower's rows as a static input, on the low-level runtime. 3,325 MB with the `g256` tower; the
  `g448` tower (663 MB) downloads when first asked for. `Decision.Timing` gains `imageSeconds` and `decoderSeconds`
  (nil for the text models). On an M4 Max through `decide-cli parity`, downloaded from the catalog pin: 108/108 slots
  argmax-identical to the author's fp32 read-out, max |Δp| 0.0103, letter logits bit-equal to the zoo's Swift run;
  the zoo gated the same files on an iPhone 18 Pro (device JIT, 108/108; the app needs the increased-memory-limit
  entitlement), the kit has not run on a phone. Not behind `/v1/systemone`: the wire form has no image field.
  `DeciderVisionTests` (the fixture's 76 prompt rows against the author's ids, with the tokenizer),
  `DeciderVisionSmokeTests` (opt-in via `KIT_DECIDERVISION_*`).
- **Audio8-TTS-Preview-0.6b** — catalog id `audio8-tts-preview-0.6b` (`kind: tts`), driven by the new
  `Audio8TTS` (`Sources/CoreAIKit/Audio8TTS/`): Edge0's DualAR text-to-speech (Fish Audio S2 Pro design), 11
  languages, zero-shot voice cloning from a 0.5–30 s reference (`Audio8Voice`: the reference's codec codes +
  transcript). One Core AI call per 46 ms frame: the slow AR step, the publisher's top-k / top-p / temperature
  Gumbel-max draw with the RAS rule and the fast AR's ten rows run inside the `frame` graph; the host supplies the
  uniform draws (`Audio8NoiseSource`, seeded by default) and streams 32-frame chunks through the causal codec.
  `KitSpeaker(catalog: "audio8-tts-preview-0.6b")` dispatches it (44.1 kHz). Gated in the zoo on 18 fixtures against
  the publisher's fp32 code (draws 1,671 / 1,695 semantic and 14,711 / 15,093 codebook, Fun-ASR round trip at the
  oracle's level) and on an M4 Max in Release (about real time, RTF 1.05 measured under other load); iPhone not yet
  measured. `Audio8SmokeTests` (opt-in via `KIT_AUDIO8_*`).
- **Fun-ASR-Nano-2512** — catalog id `fun-asr-nano-2512` (`kind: asr`), driven by the new
  `KitFunASRModel` (`Sources/CoreAIKit/FunASR/`): a kaldi-fbank + LFR front end, funasr's ChatML prompt
  with the audio rows as `vocab + slot` ids (hotwords, language and itn options) and the decoder's
  63-row `audio_embeds` static input, like the Qwen3-ASR path. `KitTranscriber(catalog:)` dispatches
  it. Chinese (dialects, Cantonese), English and Japanese; encoder fp16-weights/fp32-math 450 MB +
  decoder int8 759 MB, both JIT `.aimodel`s for macOS and iOS. Gated in the zoo on 155 clips against
  the fp32 funasr oracle (150 exact, 5 knife-edge, 0 above the margin floor) and on an iPhone 18 Pro
  (device JIT, RTF 0.075, first load 5.1 s then 0.9 s); `FunASRSmokeTests` (opt-in via `KIT_FUNASR_*`).
- **8-speaker diarization: `nemotron-3-diarization`.** NVIDIA's Nemotron-3-Diarization
  (OpenMDW-1.1) tracks up to 8 speakers at 10 ms. It runs behind the same `KitDiarizer` as
  `sortformer-diar-v2` (4 speakers at 80 ms): `KitDiarizer(catalog: "nemotron-3-diarization")`,
  or `MeetingTranscriber(diarizer: "nemotron-3-diarization")`. `CoreAI.transcribeMeeting` and
  `MeetingTranscriber`'s default stay on `sortformer-diar-v2`.

  The download is 200 MB on either platform: the GPU graph, run in low latency (0.72 s chunks,
  0.32 s look-ahead), and a `host/` folder beside it with the projection, the silence row, the mel
  filterbank and the Hann window. The host code is the model zoo's Swift port, copied into
  `Sources/CoreAIKit/Audio/NemotronDiarizer`. Against transformers' fp32 reference, speaker
  activity agrees on 99.9987 % of a 97.6 s clip and 100 % of a 21.5 s clip. A chunk takes
  15.4–15.9 ms on an M4 Max GPU, measured with another job on the GPU, and 30.1 ms on an iPhone
  17 Pro GPU. `NemotronDiarizerTests` checks one speaker-cache update and one mel chunk bit for
  bit against the zoo's host, with no weights and no audio.

  `SpeakerSegment` now carries its `frameSec`, 0.08 unless given. Each diarizer reports its own
  `nSpk` and `frameSec`. `diarize(samples:bridgeFrames:)` defaults to `nil`, which means 0.48 s
  in the model's frames. The Sortformer path gives the same results as before: bit-identical
  activity and the same turns on both clips. `Examples/Meeting` gains `--diarizer`,
  `--asr system` and `diarize-gate`, which checks a diarizer against a reference's per-frame
  probabilities.

- **Zero-shot text classification: `gliner2.5-decide`.** fastino's GLiNER2.5-Decide (Apache-2.0)
  answers any tasks with any labels, named at call time, from one forward: `TextClassifier()`
  downloads it (`ModelID.gliner25Decide`), `classify(_:tasks:)` returns every label's probability
  per task. The host follows gliner2 2.0.0's collator and decision rule; `textclassify-cli --gate`
  checks both against the zoo's fixtures. Before this, `TextClassifier` loaded only a local export.
  `Examples/TextClassify` downloads the catalog model when no `--bundle` is given. The
  entry's kind is the new `textClassification` (a kit built before it decodes the entry as
  `unknown` and leaves it out of `available(_:)`; `decision` would list it in `systemone models`,
  whose `TypedDecisions` cannot load it). Download: 1,756 MB on macOS and on iOS.

- **`Examples/TextClassify` gains the inbox app.** A support inbox of synthetic messages, sorted on
  one tap: every message gets an intent, an urgency and a sentiment from one forward of
  `gliner2.5-decide`, and the counts and the measured time (the median milliseconds per message,
  messages per second, the total) are on screen, on iPhone and Mac. `textclassify-cli --inbox
  <count>` sorts the same inbox headless through the same `InboxSorter` and prints the same
  numbers. The inbox is generated from a seed (an invented shop, plain item names, first names
  only). `-autoplay 1 -log 1` runs it unattended and writes the result as JSON, for a recording or
  a phone read back over `devicectl`. 1,000 messages took 40.9 s on an iPhone 18 Pro (iOS 27.0,
  GPU, 39.2 ms median per message; the phone holds about 38 ms for the first 20 s of a run and
  slows from there, 1.25–1.5× by 41 s over five runs) and 30.1 s on an M4 Max (30.0 ms),
  2026-09-26.

### Fixed

- **VibeVoice, VoxCPM and VoxCPM2 stop at the end of their KV cache.** Their decode graphs hold a
  fixed KV cache of 512 positions and write it at each step's position, and the kit did not stop
  before the end: a VibeVoice voice with a long prompt (de-Spk0_man takes 510 positions, kr-Spk1_man
  421) or a VoxCPM text whose tokens and frames came to 512 or more ran steps outside the cache, and
  what came out of them was never checked. `StatefulGraphModel` now reads the cache's length from
  the graph's state (`capacity`), and `step` throws `VisionError.kvCacheFull` for a `pos` at or past
  it. VoxCPM and VoxCPM2 end the clip where the cache ends (the text's tokens and the clip's frames
  take one position each, and the decode after the last frame, which nothing read, no longer runs)
  and throw `VoxCPMError.textTooLong` for a text of 511 tokens or more; a long text ends early, so
  pass one sentence at a time. VibeVoice ends a sentence where a cache ends, so with kr-Spk1_man a
  long sentence ends early, and throws `VibeVoiceError.voiceFillsCache` for de-Spk0_man, whose
  prompt leaves 2 positions. The en-* voices, the default ones, stay inside the cache. Inputs that
  stay inside the cache give the same output as before.

- **Unlimited-OCR stops at the end of its KV cache.** Its decoder holds a fixed KV cache of 2,048
  positions and the image prompt takes 115 of them, and the kit did not stop before the end: a
  `maxTokens` above 1,933 ran decode steps outside the cache, and what came out of them was never
  checked. `KitDocReader` now reads the cache's length from the decoder's state and stops a read at
  1,933 tokens, and a decode step at or past the end throws `VisionError.kvCacheFull`. The default
  `maxTokens` of 1,024 stays inside the cache; a read that stays inside it returns the same text
  as before.

- **A graph compiled for one iPhone is picked only on that iPhone.** The loaders that pick their
  own graph took an AOT `.aimodelc` over the JIT `.aimodel` on iOS, most of them by the name
  `.h18p.aimodelc`, the iPhone 17 Pro's. The iPhone 18 Pro (`h19p`) refuses that graph
  (`incompatibleCompiledAssetArchitecture`) and falls back to nothing, even with the JIT graph
  beside it. `GraphBundle` is now the one rule, and the diarizers, the separator, the forecaster,
  VibeVoice, VoxCPM, VoxCPM2, the Nemotron and Parakeet ASR loaders and the encoder decider use it:
  the AOT graph when it was compiled for this device (`AIModel.deviceArchitectureName` against the
  `<arch>` of `<name>.<arch>.aimodelc`, or of the `<function>-<arch>` files inside), else the JIT
  `.aimodel`, else the kit's error naming the architectures the bundle was built for
  (`KitBundleError.noGraphForDevice`). The Mac follows the same rule; `GraphBundle` used to prefer
  any `.aimodelc` there too. `VibeVoicePaths.inBundleDir` now throws; the `aot(root:arch:)` builders of
  VoxCPM, VoxCPM2, PocketTTS and DotsTTS default to this device's architecture (was `h18p`), and
  `StableAudioPaths.resolve(root:aot:)` names it. From the catalog, VibeVoice, VoxCPM and VoxCPM2
  still load on the iPhone 17 Pro only, as in 0.7.3: their pins have not moved, and `ios/` there
  holds only that phone's graphs. On another iPhone they now throw that error.

- **Four catalog models name their JIT graph on iOS.** `sortformer-diar-v2`,
  `nemotron-3-diarization`, `melband-roformer-vocal` and `timesfm-2.5-200m` pointed iOS at the
  iPhone 17 Pro's AOT graph, which only that phone loads. They now name the `.aimodel` the Mac
  downloads, which an iPhone specializes on its first load (Nemotron-3-Diarization on an iPhone 18
  Pro: 0.78 s the first time, 0.16 s after). `ModelID.sortformerDiarV2` names it on both
  platforms. Whisper and VibeVoice keep `ios` as their path; at their pins it still holds the
  iPhone 17 Pro's graphs (Nemotron 3.5 ASR's pin moves to the JIT graphs, below).

- **The Nemotron-3-Diarization graph compiles for x86_64 again.** `N3DGraph` read and wrote
  `Float16` arrays without the guard the other ten files carry
  (`#if !((os(macOS) || targetEnvironment(macCatalyst)) && arch(x86_64))`), so a Release build of
  any macOS app linking CoreAIKit failed on the Intel slice (`'Float16' is unavailable in macOS`).
  The diarizer is new in this release, so no released version had this failure. On an Intel Mac a
  float16 N3D bundle now throws the contract error instead; the float32 bundle is unaffected.

- **Four catalog pins move to the JIT layouts.** `timesfm-2.5-200m`, `vjepa2-vitl-ssv2`,
  `nemotron-3.5-asr-streaming-0.6b` and `gliner2.5-decide` are pinned to the Hub revisions of
  2026-09-26 whose `ios/` holds the JIT graphs (the compiled ones moved to `ios-h18p/`,
  GLiNER2.5-Decide's to `ios-h19p/`), so an iPhone of any generation loads them; `sizeMB` follows
  (GLiNER2.5-Decide on iOS 1,958 → 1,756 MB). A kit built before this release reads those four
  with its old rule too. `vibevoice-realtime-0.5b` and `voxcpm-0.5b` stay on their previous
  revisions: the old loaders open `ios/<name>.h18p.aimodelc` by name, and the live `catalog.json`
  reaches every shipped kit, so moving those two pins would stop them on the iPhone 17 Pro. They
  move in a later catalog update (the two Hub repos already carry the JIT layout, `b4480f87` and
  `38fc0aea`); from then an app built with 0.7.3 or earlier no longer loads these two on the iPhone
  17 Pro, while 0.8.0's loaders take the JIT graphs on any iPhone. `voxcpm2-2b` also stays on its
  previous revision (`e03d15d1`).

- **`ModelID.gliner2PII` is pinned.** Its `ios/` carried the iPhone 17 Pro's compiled files beside
  the JIT graph, which the iPhone 18 Pro refuses; since 2026-09-26 it holds the JIT graph alone
  (627 MB). The preset read `main`, and an app that had downloaded the old `ios/` kept it, since
  the cache is keyed by revision; the pin (`74fb5c1`) moves the cache path.

- **`InformationExtractor` opens a graph compiled for this device.** It looked for a `.aimodel`
  alone, and GLiNER2-PII's `ios-h18p/` at that pin holds the iPhone 17 Pro's `.h18p.aimodelc` and
  no `.aimodel`, so the folder could not be opened. A `*.<arch>.aimodelc` compiled for this device
  now wins over the `.aimodel`, as in `GraphBundle`; a folder with the JIT graph alone loads as
  before.

- **An iPhone takes the graphs its repository compiled for it.** A model whose path is `ios` (the
  catalog's iOS variants, and the presets that leave `path` nil) always downloaded `ios/`, so an
  `ios-<arch>/` folder, the same bundle compiled for one iPhone generation, was reached only by a
  caller who wrote its path. `ModelStore` now lists `ios-<arch>/` first, `<arch>` being
  `AIModel.deviceArchitectureName` (`h18p` on an iPhone 17 Pro, `h19p` on an 18 Pro), and takes it
  when the Hub has files there; on a 404 or an empty tree it takes `ios/`, one listing more. Any
  other error of that listing is thrown, not read as absence. A copy already on disk is used,
  whichever folder it is, and the Hub is not asked, so an `ios/` downloaded before stays in use;
  `localURL(for:)`, `delete(_:)` and the offline fallback look in `ios-<arch>/` first.
  `remoteSize(of:)` and `downloadPlan(for:)` follow the folder a download takes; the catalog's
  `sizeMB` stays the `ios/` figure, and an `ios-<arch>/` can be larger. At the current pins an
  iPhone 17 Pro takes `ios-h18p/` for `vjepa2-vitl-ssv2`, `nemotron-3.5-asr-streaming-0.6b` and
  `ModelID.gliner2PII`, and an iPhone 18 Pro takes `ios-h19p/` for `gliner2.5-decide`. Every other
  path, and the Mac, is unchanged. On iOS `CoreAIKitCore` now imports Core AI, for the
  architecture's name alone.

### Known issues

- On an iPhone 18 Pro with iOS 27.2 (build 24B5099f), Qwen3 0.6B (`qwen3-0.6b`) answers with
  unreadable text from its first token, and ChatDemo's entry check fails. 0.7.3 gives the same
  text, so this is not new in 0.8.0. The cause is not known. Only this phone and OS build were
  tried. The phone compiles the model's iPhone build (`ios/`) the first time it loads; not checked
  yet: a build compiled ahead of time for the iPhone 18 Pro, a forced recompile on the phone,
  other iPhones, other iOS builds, and running on the GPU only. On a Mac with macOS 27.0 the
  model answers correctly.

## [0.7.3] — 2026-09-25

A patch, additive. The package deploys to macOS 26 / iOS 26 (was 27): an app or package with a
26 floor can depend on the kit and use Core AI behind `#available(macOS 27, iOS 27, *)`; models
still run on 27 only (#56, @mattt). Apple's on-device foundation model is a decision backend
(`FoundationModelDecisions`, `systemone serve --backend fm`). Catalog sizes are measured decimal MB,
and the MinerU, GLM-OCR and Nemotron loaders download their pinned revision. `exact: "0.7.2"`
resolvers move to `0.7.3`; `from:` resolvers pick it up. Built and gated on macOS 27.0 (26A428) and
Xcode 27 (27A266a).

### Added

- **Deploys to macOS 26 / iOS 26.** The package floor is macOS 26 / iOS 26 (was 27), so an
  app or package with a 26 floor can depend on the kit and use Core AI behind
  `#available(macOS 27, iOS 27, *)`. Everything that touches Core AI, plus `SystemTranscriber`,
  `FoundationModelDecisions`, `TranscriptRenderer` and `VLPromptRenderer` (27-only Speech and
  Foundation Models APIs), is `@available(macOS 27, iOS 27, *)`; `CoreAIKitCore`, the `Decision`
  types, `SystemOneServer` and `CoreAI.Op` stay at 26. `systemone` and `coreai-doctor` exit with
  a message below 27. On x86_64 macOS the Float16 paths are compiled out, the same guard as
  coreai-models 0.2.8-zoo. Models still run on 27 only. (#56, @mattt)

- **Apple's on-device foundation model as a decision backend.** `FoundationModelDecisions`
  (`Sources/CoreAIKit/Decide`) answers typed questions on the FoundationModels framework's
  `SystemLanguageModel.default` by guided generation: a choice is an enumeration of its option
  ids, a noul a Bool, a score an Int within its levels, sampled greedily, so the model can only
  answer with a listed value. Nothing is scored — the framework exposes no logits — so an answer's
  probabilities are one-hot (1 on the generated value), its confidence 1, and a `SystemOne.Response`
  from it carries `metadata` (`probabilities: one-hot`, `calibration: none`). The state goes into
  the session's instructions once; consecutive questions on the same state continue one
  transcript (`Configuration.shareSession`, the analogue of `sharePrefix`), or each starts a new
  session. A guardrail violation, a model refusal and a prompt past the context window are
  `DecisionError.refused`, a server's 422. `init` throws with the reason when Apple Intelligence
  is unavailable. `DecisionBackend` is the protocol both it and `TypedDecisions` satisfy;
  `SystemOneServer` takes either (`init(backend:)`; `decider` is now optional), and
  `decide-cli ask | bench | filter | serve --backend fm` answer on it (the model id is
  `apple-foundation-model`). No catalog model's path changes.

### Fixed

- **Download sizes are in one unit, and measured.** `systemone models` showed
  `apus-decision-v1-4b` as a 5.5 GB download. It is 5,770,814,420 bytes: 5.8 GB. Everything that
  reads `sizeMB` counts decimal megabytes: `capability()`, the residency estimate, `systemone
  models`, the docs. 34 of the catalog's 111 variant sizes were MiB instead (bytes / 1,048,576),
  4.9% low. Another 21 were more than 2% off for other reasons, among them round-number
  estimates, subtrees a loader downloads left out (VibeVoice's glue, voices and embedding table,
  369 MB), and iOS figures above what the iOS subtree holds (VoxCPM2: 5,658 MB declared, 4,727 MB
  downloaded). `scripts/measure-catalog-sizes.py` now measures all 111 at the pinned revision and
  writes `catalog.json` and the built-in copy together. CI runs its `--check`, which fails on a
  size more than 2% off. `systemone models` and apps that load the live catalog already show the
  new sizes; `capability()`, the residency estimate and the MCP `models` tool read the built-in
  copy, which carries them from this release. Docs and examples that quoted an old size quote the
  new one.
- **`KitMineruReader(catalog:)`, `KitGlmOcrReader(catalog:)` and `KitNemotronModel(catalog:)`
  downloaded the model repo's `main`**, not the revision the catalog entry pins. An upload to one
  of those repos would have reached apps without a reviewed pin bump. They now download the
  pinned revision, as every other `catalog:` initializer does; `CoreAI.read` reaches the first
  two. On 2026-09-24 `main` held the same files as the pins under the paths they fetch. A copy
  cached from `main` is not reused while online: the first load after updating downloads the
  pinned revision again (2.6 GB for MinerU, 1.7 GB for GLM-OCR, 1.3 GB for Nemotron).

### Docs

- `docs/SYSTEM_ONE.md` "Which model": JevBench's public items on eight catalog models on a Mac
  and five of them on an iPhone 17 Pro (2026-09-24), with accuracy, time per question, download
  size and option limit per model, and when to name `apus-decision-v1-4b` instead of the
  default. The default stays `minicpm5-2b` on every platform.
- `docs/SYSTEM_ONE.md`, `TypedDecisions`: the iPhone's 1,024-token limit is the pipelined engine's,
  which chat generation runs on. A decision runs on the sequential engine, where `minicpm5-2b`
  read prompts up to 3,789 tokens on an iPhone 17 Pro with the Mac's answer on all 111 JevBench
  hard items (kit 0.7.1). The docs had told decisions to stay under 1,024 tokens.
- `docs/SYSTEM_ONE.md` "What it costs", `Examples/Decide/README.md`: the iPhone's time per
  decision on kit 0.7.1, where a recurrent hybrid reuses the checkpointed state: 263 ms on
  `openthai-systemone`, 517 ms on `decider-0.8b`, 1,040 ms on `qwen3.5-2b-decision` (101 ms on
  `minicpm5-2b`). The pages had the figures from before the checkpoint and said the phone had
  not been measured with it.

## [0.7.2] — 2026-09-24

A patch. With the default engine, `ChatSession(model:)` and `init(bundleAt:)` no longer stop the
process on the zoo's decode-only chat models. The examples' lockfiles now pin the swift-huggingface
version the package requires. `exact: "0.7.1"` resolvers move to `0.7.2`; `from:` resolvers pick it
up. Built and gated on macOS 27.0 (26A428) and Xcode 27 (27A266a).

### Fixed

- **`ChatSession(model:)` stopped the process on a zoo decode-only model.** With the default
  `.auto` engine, loading a catalog model by its `ModelID` (as the quickstart does), or a local
  bundle through `init(bundleAt:)`, left prompt chunking on. On the zoo's decode-only ports, whose
  bundle names carry `_decode_` (`qwen3.5-2b`, `lfm2.5-1.2b`, `granite-4.0-h-1b` and the other chat
  models among them), the first prompt of more than one token then ended in a fatal
  shape-substitution error. `ChatSession(catalog:)` was not affected: it takes the catalog's
  `pipelined` hint, which already turned chunking off. Those bundles now prefill one token per step
  on every engine, the rule `TypedDecisions` already applied. `ChatSessionSmokeTests` on the
  `qwen3.5-2b` bundle crashed before the change and passes after it.
- **The examples' lockfiles pinned swift-huggingface 0.9.0**, below the package's own
  `from: "0.11.0"`, so building an example rewrote its `Package.resolved`. They pin 0.11.0, as the
  root does.

## [0.7.1] — 2026-09-24

A patch: a macOS app that links CoreAIKit builds in Release again, and the ChatDemo and Speak
Xcode projects resolve the release they ship in. The `coreai-models` pin moves from 0.2.7-zoo to
0.2.8-zoo: the same arm64 code, plus an x86_64 guard. `exact: "0.7.0"` resolvers move to `0.7.1`;
`from:` resolvers pick it up. Built and gated on macOS 27.0 (26A428) and Xcode 27 (27A266a).

### Fixed

- **A macOS app that links `CoreAIKit` failed its Release build.** A Release build compiles every
  package for all of ARCHS_STANDARD, x86_64 included: Archive does, and so does Run in the
  examples, whose schemes run Release. coreai-models 0.2.7-zoo declares a macOS 26 floor, so
  Xcode compiled it for x86_64 as well. Three of its files use `Float16`, which x86_64 macOS does
  not have: 39 errors in `CoreAILanguageModels`, for the examples that link `CoreAIKit` and for
  any app on 0.7.0. `swift build` compiles for the host's architecture only and passed.
  coreai-models is pinned to `0.2.8-zoo`, which adds upstream's own x86_64 guard to those files.
  The arm64 code is unchanged: `decider-0.8b`'s fixture reads bit-identical, 44 of 44 rows. CI now
  builds `Examples/Transcribe` that way (`example-app-release`).
- **The ChatDemo and Speak apps were built against CoreAIKit 0.4.1.** Since 0.4.2, every release
  moved the examples' `Package.swift` (their CLIs) to the new tag but left `project.yml` and the
  generated Xcode project at `exactVersion: 0.4.1`. The apps opened from a 0.7.0 checkout therefore
  built against 0.4.1. Both projects now resolve 0.7.1, and their READMEs name it.

### Docs

- `Examples/Decide/README.md`: JevBench's 231 public items on eight catalog models (Mac,
  2026-09-24), with a one-line link from `docs/SYSTEM_ONE.md`.

## [0.7.0] — 2026-09-24

Decisions on a recurrent hybrid reuse the state: the catalog's five hybrid decision models
prefill a state once and each later question only its own tokens, 2.5–8.1× faster per decision
on an M4 Max, through coreai-models 0.2.7-zoo's engine checkpoint. `CoreAI.systemOne` is the
hosted System One call as one op; a choice lists up to 255 options where the model can read that
many; `qwen3.5-2b-decision`, `system-one-scorer-4b` and the encoder model `laya-multilingual` join
the catalog, with catalog-fitted temperatures and token-level scoring (`logits(for:)`). A minor:
the 0.6.0 catalog id `apus-openjev-v1-4b` becomes `apus-decision-v1-4b`, a request that repeats a
question id is refused, and the calibrated models read at new probabilities (the same answers);
`exact: "0.6.0"` resolvers move to `0.7.0`. Built and gated on macOS 27.0 (26A428) and Xcode 27
(27A266a); the `coreai-models` runtime pin moves from 0.2.4-zoo to 0.2.7-zoo.

### Removed

- **`openjev-27b`** — withdrawn from the catalog (its Hub repo is now private) pending the source
  model's training-data provenance. It entered the catalog after 0.6.0 (under Added below), so no
  tag carries it.

### Changed

- **`apus-openjev-v1-4b` → `apus-decision-v1-4b`** — the catalog id, display name and Hub repo
  (`mlboydaisuke/APUS-Decision-v1-4B-CoreAI`; the old URL redirects) no longer carry the source
  model's product name. The source attribution stays on the card and in `base_model`.
- **Decisions on a recurrent hybrid reuse the state** — a hybrid (Qwen3.5, LFM2.5, Granite 4) on
  the sequential engine cannot rewind its recurrent state, and every decision used to re-prefill
  its whole prompt; the catalog's `decider-0.8b`, `openthai-systemone`, `qwen3.5-2b-decision`,
  `apus-decision-v1-4b` and `system-one-scorer-4b` are such hybrids. `TypedDecisions` now
  checkpoints the state after a state's prefix — `prefill(_:)`, or the first question on a new
  state — with coreai-models 0.2.7-zoo's `InferenceEngine.checkpoint()`, and each later question
  on the state restores it and prefills only its own tokens. Eight questions on one state on an M4
  Max (2026-09-24), per decision, checkpointed vs every prompt from scratch: 186 vs 825 ms
  (`decider-0.8b`), 120 vs 696 ms (`openthai-systemone`), 220 vs 1,297 ms (`qwen3.5-2b-decision`),
  1,211 vs 3,081 ms (`apus-decision-v1-4b`), 719 vs 5,851 ms (`system-one-scorer-4b`). The answers
  are bit-identical to the from-scratch path on the fixtures of the first three (44, 50 and 58
  rows) and, for the two 4B models, on eight questions over two states with one revisited;
  `minicpm5-2b`, an attention model, reads its rows as before, bit for bit. The first question on
  a new state carries the prefix pass in its timing and reports what that pass reused.
  `logits(for:)` returns to the checkpoint the same way; `prefill(tokens:)` takes none. The
  internal `rewind(to:)` reports the engine's own count after the reset, which on a checkpointed
  hybrid can be the checkpoint's position below the index asked for.
- **coreai-models pinned to `0.2.7-zoo`** (was `0.2.4-zoo`) for the checkpoint above. The bump
  also brings `0.2.5-zoo` — the engine stops at a stop sequence instead of decoding to
  `maxTokens`, so a chat turn on the pipelined engine ends with its answer (a 14-token LFM2.5
  1.2B answer under a 2,048-token cap: 8.3 s → 0.2 s on an M4 Max, the fork's measurement) — and
  `0.2.6-zoo`, which declares a macOS 26 / iOS 26 floor with `@available(macOS 27, iOS 27, *)` on
  everything that touches Core AI; this package's floor stays 27. All lockfiles follow.

### Added

- **`CoreAI.systemOne`** — the hosted System One call as one op: a request in the `/v1/systemone`
  form in (`SystemOne.Request`; the request's bytes with `json:`; or `state:` and `questions:`
  keyed by the caller's ids, in the order the answers come back) and the response in that form
  out. `SystemOne.Response` holds the typed answers in request order (`response["queue"]?.choice`),
  `usage`, `stateTokens`, the whole request's `milliseconds`, and the wire object as `value` /
  `dumps()` — byte for byte what `systemone serve` returns. The model is `options.model`, else the
  request's own `model`, else `CoreAI.decide`'s default, from the same cache under the same
  one-request-at-a-time rule; bytes the wire refuses throw `SystemOne.WireError` before any model
  loads. `TypedDecisions.systemOne(_:)` is the model-level call: every question checked against the
  model's option count first, the state prefilled once, each question decided against it.
  `SystemOne.Request` gains initialisers for a request built in Swift, a structured state included
  (serialized the reference way). `SystemOneServer`, `SystemOneMCPServer` and `systemone ask` now
  answer through this one path; their replies are unchanged. Checked against the decider's own API
  on the zoo's 13-request fixture (`SystemOneDeciderSmokeTests`, opt-in with `KIT_DECIDER_FIXTURE`):
  on `decider-0.8b` every one of the 36 answers names the author's option, and every probability,
  expected score, level fit and fit mass is within 0.02 of the author's fp32 assembly (max 0.016, on
  a five-level fit mass; M4 Max, 2026-09-23, GPU shared).
- **A choice lists up to 255 options**, the hosted API's width, where the model can read that
  many. `minicpm5-2b` reads A–Z and, past 26 options, the numbers "1"…"255" under a system line
  that asks for the number; `decider-0.8b` reads its author's labels A–Z, AA, AB, … (its 44-row
  fixture now passes whole, the 255-option row included); `system-one-scorer-4b` scores 255 rows
  (was 64). `TypedDecisions.maxOptions` is each model's own count: 26 on `qwen3-0.6b`, whose
  tokenizer has no single-token numbers past 9, and 16 on `apus-decision-v1-4b`. A question of
  16 options or fewer renders token for token as before. Why numbers: on 61 synthetic rows of
  17–255 options, `minicpm5-2b` picked the named option on 58 read at numbers and on 43 read at
  two-letter labels, where it answers one letter of the label. A 255-option prompt is 1,965
  tokens on the decider's fixture row and 3,100–4,200 in the chat form, over the 1,024 a chat
  model's prompt may take on an iPhone, so on a chat model it is a Mac call; the decider's row
  ran on the iPhone 17 Pro in 70 s (2026-09-23).
- `decide-cli oracle --dump-prompts <path>` writes each row's token ids and answer-slot ids in
  the `--prompts` shape. A row whose prompt outgrows the model's context is skipped and listed
  instead of ending the run.
- **Encoder-type decision models: `Decision.Format.encoder`.** A bundle whose `metadata.json`
  declares `decision.head == "encoder"` (laya multilingual) is recognised by both `TypedDecisions`
  initialisers before anything reads it as a language bundle, and answers in one forward pass per
  question, read at the mask marker in front of each option, at the temperature the bundle declares
  per question type and option count. `prefill` tokenizes the state once; recent questions' tokens
  are reused. `TypedDecisions.Configuration.computeUnits` picks the graphs' compute units (the GPU
  by default). `EncoderPrompt`, `EncoderReadout` and `EncoderDecider` are the low level
  (`decideRow` for the raw numbers). `decide-cli parity` reads `coreai-encoder-fixtures/1` — tokens
  and markers with only a tokenizer (`--tokens-only --tokenizer`), the raw logits with a bundle —
  and `--compute` reaches every command. On the iPhone 17 Pro the catalog's `ios/wfp16-s256`
  bundle passes the same 201 rows (argmax 81/81, max |Δp| 8e-6) at 47 ms per decision on the GPU
  with the state shared (53–55 ms per fixture row);
  a Neural Engine preference misses the bar there too (`Examples/Decide/README.md`).
- `Examples/Decide/conformance/` — `check.py <base_url>`: 22 requests in the hosted System One
  forms and the shape each answer must come back in (types and keys), for this server or any
  other that speaks the route; `calibration.py`: accuracy, NLL, Brier, top-label ECE and a
  fitted temperature from `decide-cli oracle` output on SemIf's `authored144`.
- `CatalogEntry.calibration` (`CatalogEntry.Calibration`: `temperature`, `byType`,
  `temperature(forType:)`): the temperature a model's decisions are read at by default, fitted
  by the maintainer. catalog.json keeps what it was fitted and reported on (`fit`, `report`) in
  the same object; the kit reads only the temperatures.
- `DecisionCalibration`: `rescale` (a distribution re-read at another temperature — exact when it
  is one softmax), `fitTemperature` (least NLL on `calibration.py`'s grid), `metrics` and
  `familyMetrics` (accuracy, balanced accuracy over the right options' ids, NLL, multi-class
  Brier, top-label ECE), each defined as the script defines it.
- `decide-cli calibrate --fit <rows> --report <rows>`: a temperature per question type fitted on
  one labelled fixture and read on another, before and after, per family. It refuses a row id in
  both sets and prints what else they share (situations, source rows, states); `--record`
  writes the catalog record, `--out` / `--out-raw` the rows `calibration.py` reads.
- **`decide-cli --no-share`, `--engine-log` and `parity --dump-probs`** — `--no-share` prefills every
  prompt whole (`TypedDecisions.Configuration.sharePrefix = false`) for any command, the
  from-scratch side of a comparison; `--engine-log` prints the inference engine's own log lines (a
  checkpoint's size and copy time among them); `parity --dump-probs <rows.jsonl>` writes each
  row's probabilities, argmax, prompt and reused tokens, and time.
- **`qwen3.5-2b-decision`** — chaoliangUNSW's Jev-Style-Qwen3.5-2B-Decision (Qwen3.5-2B-Base
  fine-tune, English, Apache-2.0; its calibration temperature folded into the weights, the author
  reports ECE 0.017) as a catalog `decision` model with its readout: `Decision.Format.decisionFunction`,
  the author's plain-text prompt without a chat template read at the space-prefixed letters ` A`–` Z`
  (up to 26 options), T = 1. On the author's 58-row fixture the kit's rows are token- and
  slot-identical to the author's and argmax-identical to the fp32 reference on 58/58 for both
  bundles (int8 max |Δp| 0.0079, fp16 0.0058; `decide-cli parity`); 0.798 mean family balanced
  accuracy on SemIf's 144 English rows through the kit. Mac and iPhone (2.9 GB int8; no iPhone
  number yet).
- **`system-one-scorer-4b`** — pngwn's system-one-qwen3.5-4b-scorer (a Qwen3.5-4B-Base LoRA with
  a scalar scoring head, English, **CC BY-NC 4.0**) as a catalog `decision` model with its readout:
  `Decision.Format.scalar`, one `State:` / `Question:` / `Option:` row per option with the state cut
  from its end to fit 384 tokens, the rows' scalars softmaxed at the author's temperature 1.75 —
  both declared by the bundle's metadata (`decision.head == "scalar"`), which is how the format is
  resolved. Up to 64 options; a yes/no is the rows `yes` / `no`, a score one row per level. On the
  author's 48-question, 280-row fixture the kit's rows are token- and slot-identical on 280/280 and
  argmax-identical to the fp32 readout on 48/48 for both bundles (int8 max |Δp| 0.0110, fp16 0.0037;
  `decide-cli parity`, which reads `coreai-scalar-fixtures/1`); 0.844 mean family balanced accuracy
  on SemIf's 144 English rows through the kit. Mac only (5.1 GB).
- **`Decision.Format.letterList`** — the lettered option list under the chat template that OpenJev's
  helper sends (`State:`, `Question:`, `Options:` as `[A] key: description` lines, "Answer with the
  letter of the best option only."), read at the bare letters A–Z then a–z (up to 52) at the
  temperature the bundle declares, a yes/no calibrated the helper's way (`decision.readout ==
  "letters"` with `temperature` and `noul` in metadata.json); `decide-cli parity` reads the helper's
  fixture rows.
- **`openjev-27b`** — OpenJev (the OpenJev project's Qwen3.8-27B fine-tune; English, German, French,
  Hindi, Chinese, Japanese; **CC BY-NC 4.0** for the weights), the open model behind its
  `/v1/systemone` helper, as a catalog `decision` model with `format: letterList`. On the author's
  61-row fixture the kit's rows are token-, slot- and argmax-identical to the helper's own readout
  on 61/61 (int8 max |Δp| 0.0003; a yes/no compared after the helper's calibration); 0.907 mean
  family balanced accuracy on SemIf's 144 English rows through the kit. Mac only (28 GB int8hu,
  about 28 GB resident, about 8 s per decision on an M4 Max).
- **`CatalogEntry.license`** — the SPDX id of a model's weights license when it restricts use
  (`CC-BY-NC-4.0`); nil for the permissive ones. `systemone models` prints it beside the name and
  `/v1/models` adds it to the description; the zoo card has every model's exact terms.
- **Token-level scoring on `TypedDecisions`** — `logits(for:)` feeds a token sequence and
  returns the logits at its last position for the whole vocabulary (`Decision.Logits`), with
  the KV-cache prefix reuse `decide` has (`timing.reusedTokens`); `prefill(tokens:)` is the
  token-level `prefill(_:)`; `tokenizer` is the bundle's own, to render the prompt with. For
  a caller with its own readout — AnyDecisionModel's Core AI backend sums the variants of
  each label, measures the allowed-answer mass and calibrates, where `decide` takes a softmax
  over one letter token per option. `decide` is unchanged.

### Changed

- A `/v1/systemone` request that keys two questions by the same id is refused — 422,
  `duplicate question id 'q'` — instead of answering both under one key, where the second
  overwrote the first in the response object.
- `SystemOne.maxOptions` is the hosted API's 255 (was 16). `SystemOne.request(from:maxOptions:)`
  takes the loaded model's count, and `SystemOneServer` passes it, so a list the model cannot
  read is a 422 that names the count ("this engine lists at most 26 options, got 27"). The wire
  never takes more than 255. The MCP `decide` tool describes 2–255 options.
- `TypedDecisions` — and so `CoreAI.decide`, `systemone` and `SystemOneServer` — reads a catalog
  model at its entry's `calibration` when it has one. The order is `Configuration.temperature`,
  the catalog, the bundle's declaration, the prompt form's default. `minicpm5-2b` (2.93),
  `minicpm5-1b` (9.974) and `qwen3-0.6b` (11.882) carry records fitted on SemIf's
  `perturbations108`: their probabilities change, their answers do not. `minicpm5-2b` on
  `authored144`: ECE 0.167 → 0.071, Brier 0.455 → 0.411, accuracy 0.701 either way. A local
  bundle (`init(bundleAt:)`) has no catalog entry and reads as before.

### Fixed

- **`decider-0.8b` read a described option twice over the wire.** `SystemOne.request(from:)`
  writes each option's description as `key: description`, the text the chat form reads, and the
  decider form composed it again: the model read `repair: repair: Replace damaged parts`, and
  P(repair) on the fixture's one described choice came out 0.941 against the author's 0.971
  (0.972 read in Python from the same bundle). The decider form now keeps a description that
  already carries its name, as the slot, scalar and letter-list forms do; a choice built in Swift
  from separate fields renders as before. This reached every door the wire feeds — `systemone
  serve`, `systemone mcp`, the `decide` MCP tool — for a `choice` whose criteria carry
  descriptions; the chosen option did not change on the fixture.
- **Concurrent calls on one `TypedDecisions` could drive its engine at once.** The actor did
  not serialize a call: each engine `await` let another `decide` or `logits(for:)` call in to
  rewind or feed the engine under the first, which then crashed in `CoreAISequentialEngine` or
  came back without logits. Engine calls now wait their turn in a FIFO async lock, held from
  the rewind to the end of the stream and around `reset()`; a task cancelled while it waits
  throws `CancellationError` and leaves the queue (#43, @mattt).

### Docs

- `docs/SYSTEM_ONE.md`, `Examples/Decide/README.md`, README: the official TypeSafe SDKs
  measured against the local server by base URL alone; other servers that speak the form;
  the calibration table for `minicpm5-2b` and `decider-0.8b`.
- `docs/SYSTEM_ONE.md` "How many options a choice lists": the count per model, the measured
  wide-choice table for `minicpm5-2b`, and the iPhone rule (a chat model's prompt under 1,024
  tokens; a decision model on the logits engine reads longer rows there — measured 2026-09-23).
- `Examples/Decide/README.md`, `docs/SYSTEM_ONE.md`: the iPhone 17 Pro measured (2026-09-23) for
  `laya-multilingual` (201/201 rows, 47 ms per decision on the GPU; a Neural Engine preference
  misses the bar there too), `qwen3.5-2b-decision` (58/58 rows, max |Δp| 0.0070; 6 s per
  decision cool, 11 s hot — the S = 1 prefill at the phone's rate), `openthai-systemone` (50/50 rows, 0.021;
  the same 109/144 on SemIf's rows as the Mac), `decider-0.8b` (44/44 rows with the 255-option
  row) and `minicpm5-2b` on SemIf's rows (143 of 144 answers the Mac's, the one a tie).

## [0.6.0] — 2026-09-23

The System One server as one signed, notarized binary: `brew install john-rocky/tap/systemone
&& systemone serve`, and `brew services start systemone` to keep it running; `systemone mcp` serves the same decisions
to a coding agent over the Model Context Protocol. `SystemOneServer`
and `DecisionQueue` become public API, and `GET /v1/models` answers in the hosted list form
(the official TypeSafe SDK's `models.list()` reads it). A minor: API added, one example file
removed; `exact: "0.5.0"` resolvers move to `0.6.0`. Built and gated on macOS 27.0 (26A428)
and Xcode 27 (27A266a); the `coreai-models` runtime pin stays 0.2.4-zoo.

### Added

- **`systemone` — the System One server without a Swift toolchain.** A root executable
  product (`swift build -c release --product systemone`): `systemone serve [--model] [--host]
  [--port]` is the `/v1/systemone` endpoint, `ask` one decision from the shell (`--json`
  prints the wire form; the state comes from `--state`, `--state-file` or stdin), `models`
  what can decide and what is downloaded. `.github/workflows/release.yml` builds it per tag on
  the self-hosted Mac, signs it with Developer ID, notarizes it and attaches
  `systemone-<tag>-macos-arm64.zip` to the tag's GitHub Release; the formula in
  [john-rocky/homebrew-tap](https://github.com/john-rocky/homebrew-tap) installs that zip
  (`brew install john-rocky/tap/systemone`) and `brew services start systemone` keeps it on
  `127.0.0.1:8090` under launchd.
- **`systemone mcp`** — the typed decisions as tools of a Model Context Protocol server on
  stdio, so a coding agent calls the model on this machine: `claude mcp add systemone --
  "$(brew --prefix)/bin/systemone" mcp` (Codex: `codex mcp add …`; Cursor: `~/.cursor/mcp.json`;
  `decide-cli mcp` from a checkout). Tools `decide` (the `/v1/systemone` request form as
  arguments, the response as `structuredContent` and as text) and `models` (the catalog ids
  that can answer). Both revisions of the protocol are served — the `initialize` handshake of
  2025-11-25 and earlier (what Claude Code 2.1 and Codex 0.154 send) and the per-request
  `_meta` form of 2026-07-28 (`server/discover`). `SystemOneMCPServer` (the server over any
  input/output pair; `run()` returns when the input closes, after the calls in flight have
  answered, so a one-shot pipe works) and `SystemOneMCP` (the message
  forms) are public API in `CoreAIKit`, with hermetic tests over pipes. On a Mac with two model
  conversions running alongside, a three-question classification asked from a Claude Code
  session round-tripped in 1,064 ms including the model load, 285 ms of it decisions.
  `SystemOne.request(from: JSONValue)` joins the bytes overload.
- **`SystemOneServer` and `DecisionQueue` are public** (`CoreAIKit`). The HTTP/1.1 server over
  Network.framework that `decide-cli serve` carried moves into the kit, so an app serves the
  same endpoint itself (on an iPhone, `host: "0.0.0.0"` offers it to the local network);
  `run()` now returns when `stop()` is called and throws when the listener fails instead of
  exiting the process. `DecisionQueue` is the one-at-a-time funnel any concurrent caller of
  one `TypedDecisions` needs. `TypedDecisions.supports(_:)` says whether a catalog entry can
  decide here.
- **`openthai-systemone`** — iApp's OpenThai-SystemOne (Thai + English, Qwen3.5-0.8B tower,
  Apache-2.0) as a catalog `decision` model, and the readout it needs: `Decision.Format.slot`.
  A slot-head model replaces the LM head with a 256-way head read at a `<|ts_answer|>` control
  token — option i is slot i, the last slot means "none of these" — so a choice may list up to
  255 options (`TypedDecisions.maxOptions`; the letter readouts keep 16) and every answer
  carries `Decision.Answer.abstain` (also written to a `/v1/systemone` choice answer). The
  bundle declares the head and a temperature per question type in its `metadata.json`
  (`decision` block); `TypedDecisions.temperature(for:)` reports which applies. On the
  author's 50-row fixture (Thai, English and JSON states; 2–16, 40 and 255 options) the kit's
  rows are token-, slot- and argmax-identical to the author's fp32 readout on 50/50, int8 max
  |Δp| 0.0226 (`decide-cli parity`); 0.725 mean family balanced accuracy on SemIf's 144
  English rows through the kit.
- **`apus-openjev-v1-4b`** — APUS AI Lab's APUS-OpenJev-v1-4B (Qwen3.5-4B, English + Chinese,
  Apache-2.0), a decision model for browser actions and workflow steps, as a catalog `decision`
  model with its readout: `Decision.Format.sharedState`, one `Shared state:` + JSON task user
  turn under the chat template read at the letters A–P, no calibration (the author's own
  statement). A catalog entry may now name a decision model's readout (`CatalogEntry.format`),
  read after the bundle's own declaration and before the kind's default. On the author's
  48-row fixture the kit's prompts are token-identical to the author's compiled ones on all 40
  choice and yes/no rows, argmax 40/40, max |Δp| 0.0055 (`decide-cli parity`, which also reads
  the letter fixture form, `coreai-letter-fixtures/1`); 0.906 mean family balanced accuracy on
  SemIf's 144 English rows through the kit. Mac only (5.8 GB).
- `decide-cli --bundle <dir>` — any command on an unpublished bundle directory; `parity` reads
  the slot fixture form (`coreai-slot-fixtures/1`) and renders JSON states itself.

### Changed

- `Examples/Decide/CLI/Serve.swift` is gone; `decide-cli serve` is a shell over the kit's
  `SystemOneServer` with the same flags and routes.

### Fixed

- Thai, and every script that writes vowels and tones as combining marks, tokenizes through
  swift-transformers differently from the reference tokenizer: the `Split` pre-tokenizer regex
  is applied through Foundation's string search, whose matches snap to grapheme clusters, so a
  letter run keeps its marks and BPE merges differently (23 of the 50 OpenThai fixture rows).
  The slot-head path cuts each text segment with the same regex through ICU on UTF-16 and
  encodes the pieces one by one (`SlotPrompt.Encoder`). The chat and decider paths still
  tokenize through swift-transformers as before.

## [0.5.0] — 2026-09-23

Typed decisions — System One on device — enter the release train: `CoreAI.decide` /
`TypedDecisions`, the `/v1/systemone` forms and `decide-cli serve`, and the ten whole uses
in `Examples/Decide`. A minor: API added, nothing removed; `exact: "0.4.2"` resolvers move to
`0.5.0`. Built and gated on macOS 27.0 (26A428) and Xcode 27 (27A266a); the `coreai-models`
runtime pin stays 0.2.4-zoo.

### Added

- **Typed decisions** — `CoreAI.decide(state, questions)` (CoreAIOps) and `TypedDecisions`
  (CoreAIKit): a state and typed questions (`choice` of 2–16 options, `score` on 2–10 ordered
  levels, `noul` = yes/no) in, answers with probabilities out; nothing is generated, each
  question is one prompt scored at its answer slot. `TypedDecisions.prefill(_:)` runs the
  shared state prefix once and every question rewinds to it (`Decision.Timing.reusedTokens`
  reports what was kept; recurrent hybrids fall back to a full re-prefill). Loads on the
  sequential engine (or static-shape for a Neural Engine bundle) — the engines that return
  logits. Default model `minicpm5-2b`: on SemIf's 144 authored rows its int8 readout agrees
  with the published bf16 argmax on 141/144 (mean |Δp| 0.020, family-balanced accuracy 0.681
  vs 0.686 published); the official 4-bit `qwen3-0.6b` does not (59/144) and is documented
  as speed-only. `Examples/Decide`: a speech gate, a clipboard check with two Shortcuts
  actions, and a passage reranker, each decision with its measured milliseconds, plus
  `decide-cli` with `bench` and `oracle`.
- **A model trained for decisions** — `decider-0.8b` (catalog kind `decision`, the first of
  that kind: a Qwen3.5-0.8B-Base fine-tune that answers typed questions at an answer slot and
  cannot chat). `TypedDecisions` renders it in the form it was trained on
  (`Decision.Format.decider`: `Context:` / `Question:` / `Options:` / `Answer: (`, no chat
  template; a score question is one yes/no row per level, `Decision.Score.fit` keeps the
  per-level P(fits)) at its card's temperature 1.03; chat models keep the JSON-turn form
  (`.chat`). The format follows the catalog kind, `Configuration.format` overrides it for a
  local bundle. On the model's own 44-row fixture the kit's token ids, answer slots and
  probabilities are checked by `decide-cli parity`: on the 43 rows the kit can list (the
  255-option row is beyond its 16), token ids, answer slots and argmax all 43/43, max |Δp|
  0.0088 / mean 0.0009 against the author's fp32 readout (int8 bundle, M4 Max, 2026-09-22).
- `Examples/Decide` becomes five whole uses that run the same `TypedDecisions` on a Mac as on
  an iPhone: **Autofill** (copy an email and every field of a checkout form fills at once —
  the text prefilled once, one choice-among-lines question per field), **Checklist** (a
  contract read once, a list of verdicts to `noul:` / `choice:` / `score:` lines), **Sorter**
  (a folder read once per file: what needs you, then everything filed; Move files does it),
  plus the passage reranker and the speech gate. The clipboard screen folds into Autofill;
  the two Shortcuts actions stay. `decide-cli` gains `filter` (one decision per stdin line — a
  semantic grep) and `parity`; the app takes `-autoplay <screen>` (`-trigger`, `-log`, `-feed`)
  for hands-off runs and recordings.
- Five more whole uses in `Examples/Decide`, the shapes of the most-viewed System One posts
  with the model on the device: **Drive** (the model drives a car down a three-lane road, one
  choice per tick, 80 ticks in 25 s at a 40 ms median on an M4 Max), **Columns** (a CSV and
  the columns you ask for — every row read once, one decision per column; sort, save),
  **Command guard** (an agent's command log under a policy in plain words → run / ask /
  refuse; `hooks/claude-code-guard.sh` runs the same decision as a Claude Code PreToolUse
  hook), **Context** (an agent transcript's tool results scored against the question — the
  unrelated ones drop out, tokens counted by the model's tokenizer) and **Typing** (tone,
  intent and an emoji read from the text at every pause). The README records which
  question shapes read correctly on MiniCPM5 2B and which did not.
- **The `/v1/systemone` forms** — `SystemOne.request(from:)` / `SystemOne.response(model:answers:)`
  (CoreAIKit) read and write the request and answer JSON of the hosted System One API
  (`state` as a string or structured data, `questions` keyed by id with `type` /
  `instructions` / `criteria`; `answers` with `choice` + probabilities, `score` + legend,
  `noul`, `confidence`, `usage`), over an order-keeping `JSONValue` that writes what Python's
  `json.dumps(…, ensure_ascii=False)` writes, so a structured state reaches the model as the
  same bytes a Python client sends. `decide-cli serve` puts a loaded model behind that
  endpoint on this machine (`GET /v1/models`, `GET /health`, CORS open, `--host 0.0.0.0` for
  the local network); a client written for the hosted endpoint switches by base URL. One
  declared difference: at most 16 options per choice. `Examples/Decide/clients/` holds a curl
  and a Python request.

### Changed

- `TypedDecisions.Configuration.temperature` is optional: `nil` (the default) is the model's
  own — 1 for a chat model, the card's calibration for a decision model.
- `TypedDecisions.promptTokens(_:_:)` is `promptRows(_:_:)` and returns one token sequence per
  scored row (a score question under `.decider` is several).

## [0.4.2] — 2026-09-15

Built and gated on the release macOS 27 (26A428) and release Xcode 27 (27A266a); no API
changes, so `from: "0.4.1"` resolvers pick it up automatically. Device numbers in this
train were measured on the iOS 27 RC (24A435); the iOS 27 release build is 24A437 and has
not been re-measured yet.

### Fixed

- Gemma 4 E4B, 12B and 31B catalog pins move to re-saved decode bundles (`gemma-4-E4B-CoreAI` e9ba305a,
  `Gemma-4-12B-CoreAI` 266c0458, `Gemma-4-31B-CoreAI` 92bcdec5). The previously pinned bundles carried coreai-torch 0.4.0-era IR,
  which every OS 27 build since beta 2 refuses at `AIModel.load` (`LLVM ERROR: cannot unwrap empty
  odiec_module_t`), re-measured on the macOS 27 RC 26A428 on 2026-09-14. The re-saved bundles are
  the same weights with debug locations stripped and a `coreai-core 1.0.0b2` producer stamp
  (coreai-model-zoo `conversion/recovery/`).

## [0.4.1] — 2026-09-09

A patch release of the existing public API, validated on macOS 27 beta with Xcode 27
beta 5. This is not a claim of GA validation. Start from the
[versioned quickstart](https://github.com/john-rocky/coreai-kit/tree/0.4.1#quickstart).

- The starter is the catalog's Qwen3 0.6B pin, with measured download sizes and an
  explicit OS/SDK requirement. ChatDemo and Speak now depend on the public exact
  0.4.1 package in both SwiftPM and Xcode; their local-development lockfiles are removed
  so a new clone resolves the release rather than a sibling checkout.
- The runtime and model pins already on main are retained. The fixes below, previously
  available only on main, are now distributed together.

### Added

- `ModelStore(hubBaseURL:)` and `ModelStore(directory:hubBaseURL:)` select an
  HF-compatible endpoint for both model listing and file downloads ([#1](https://github.com/john-rocky/coreai-kit/issues/1)).
  The default Hub, pinned revisions and cache layout are unchanged. HF credentials are
  not copied to the custom host; URL-embedded credentials, query and fragment are rejected.

### Changed

- **The model-fork pin moves to `0.2.4-zoo`** (was `0.2.2-zoo`) — in the manifest and in every
  lockfile: the 27 SwiftPM `Package.resolved` files and the SiriAsk Xcode workspace lockfile,
  which the 0.4.0 sweep did not reach and which still recorded `0.1.1-zoo`. `0.2.3-zoo` is
  upstream `main` through apple/coreai-models#207 (2026-08-28) with the zoo patches rebased on
  top; the tags before it sat on upstream at #90 (just after 0.2.0). The change a running app can see is
  upstream #121: the pipelined composite sampler reused one execution descriptor across
  in-flight steps and garbled output at temperature > 0 (word repetitions, doubled
  punctuation). No tag before `0.2.3-zoo` has that fix. `0.2.4-zoo` then drops the fork's own
  sampler-ordering drain, which that upstream fix made redundant — on a Mac, qwen3-0.6b decodes
  **+43–52% faster** (drain vs. none, interleaved, greedy output token-identical, 12-turn
  reset/generate loops clean); iOS is not measured yet. One call site followed upstream #122's
  rename (`CoreAIRunner(from:)` → `CoreAIRunner(bundle:)`); nothing in the kit's own API moved.

### Fixed

- **Hub tree listings retry transient HTTP 429/5xx failures** up to five attempts,
  with cancellable 2/4/8/16-second waits. Exhaustion reports the final HTTP status;
  only 404 reports a missing variant, while other permanent errors fail immediately.
  File-download retries are unchanged. Adapted from
  [AurionRodgerDiablo's PR #2](https://github.com/john-rocky/coreai-kit/pull/2).

- **Long CJK streaming no longer starves.** Every streaming decode loop held text back
  while the decode contained U+FFFD *anywhere*; one stray raw-byte token — deterministic
  in long Japanese output on qwen3 — made that hold permanent, so no event dispatched for
  the rest of the turn and a FoundationModels session failed with *Session ended without
  producing a response*. The copy-pasted loops are now one `StreamingDetokenizer` that
  holds only a trailing in-progress character and emits an interior replacement character
  as-is — the same contract as the fork's `VanillaDecodingStrategy`, which is why
  `ChatSession` never starved. Reproduced and re-verified on a long English→Japanese
  translation on qwen3-0.6b through `LanguageModelSession` (before: 0 stream snapshots;
  after: the full translation streams). Applies to the FM text/vision/audio/Gemma
  executors, the ASR executor, and the guided loop.

- **Hybrid models kept their second turn.** `0.2.3-zoo` refuses a partial `reset(to:)` on
  models with recurrent state (Qwen3.5/3.6, LFM2.5, Granite 4, Nemotron-H — upstream #132
  throws `invalidState` where the earlier fork tags quietly fell back to a full reset), and
  the kit asks for exactly that rewind on every turn after the first. Reproduced on
  Qwen3.5-0.8B: turn 1 answered, turn 2 failed with *Partial reset is not supported for
  hybrid models with recurrent state*. `ChatSession` and the FoundationModels executor now
  rewind through one helper that falls back to a full reset when the engine says it cannot
  rewind, and report the tokens actually kept. A full reset costs a re-prefill of the
  prompt, nothing else — the kit feeds the full sequence either way.

## [0.4.0] — 2026-08-25

### Added

- **`CoreAI.tidyTranscript(_:)` + `KitTextNormalizer` — the other half of the dictation
  path.** The kit's ASR models all produce raw transcripts; nothing turned one into text a
  person would send. S1-mini by Superwhisper (catalog `s1-mini`, 796 MB, iPhone-verified)
  drops fillers, resolves false starts to whatever the speaker landed on, punctuates, and
  writes spoken numbers, dates, times, currency and email addresses out. Steered by the
  model's own three trained axes — `styling:` / `structure:` / `context:` — because it has no
  free-text instruction.

  It is deliberately **not** a flag on `proofread`, which is contracted to keep the wording as
  close to the original as possible: this op deletes, is English-only, and returns the empty
  string for filler-only input. And it does not ride `ChatSession`: that path sends an empty
  system prompt so every text op can share one model, while S1-mini's system prompt and
  control line are its trained input format, and `enable_thinking=False` is mandatory (leave
  thinking on and every call returns "" — a pipeline that looks like it works).

  **Long input is chunked and stitched**, which is the substance rather than a nicety: on iOS
  the shipped engine caps a growing KV cache at 1024 tokens, and the rewrite runs about as
  long as its input, so a whole meeting transcript passed in one call stops mid-sentence.
  Measured on iPhone 17 Pro — a 611-token transcript produced 413 tokens, every one
  token-identical to the Mac, then stopped at absolute position exactly 1024. Input is cut at
  word boundaries into ~450-token pieces, evenly rather than packed. `Examples/Tidy` is the
  runner (GUI + `tidy-cli`).

- **`CoreAI.capability(_:)` — the question the kit could not be asked.** `prepare` is an
  instruction ("fetch this now"); before an app can decide whether to *offer* a feature it
  needs "can this happen, and what will it cost the user". Answers `.ready`,
  `.needsDownload(bytes:)`, `.needsSystemAssets(what:)`, `.insufficientStorage(needs:free:)`
  or `.unsupportedDevice(reason:)` — offline, without touching the network, so a gallery of
  every op is not 23 round trips. `capabilities()` answers for all of them at once.

  `.needsSystemAssets` is new against the design: with transcription on Apple's backend, the
  honest answer for `transcribe` is neither "ready" nor a size — the OS may fetch a locale
  pack, and those bytes are shared with every app rather than charged to this one.

- **`coreai-doctor` — what will this app download.** `swift run coreai-doctor path/to/App`
  scans the sources for op calls and totals the models behind them, counting a model shared by
  three ops once. It asks `CoreAI.Op` rather than reimplementing the mapping, which is what
  keeps it right when a default changes — and the first thing it found was that `watch`,
  `watchDepth` and `scan` were missing from that enum, so an app using the live camera was
  being reported as having nothing to download.

- **`ModelStore.remoteSize(of:)` / `localSize(of:)` / `isCached(_:)` / `downloadPlan(for:)`** —
  sizes measured from the Hub rather than typed by hand, and the file list an adopter needs to
  hand to Apple's Background Assets. A Swift package cannot ship the downloader extension that
  framework requires; it can say exactly what to enqueue, which
  [`docs/BACKGROUND_ASSETS.md`](docs/BACKGROUND_ASSETS.md) walks through.

- **Errors for the three failures a shipped app actually hits** — `insufficientStorage`,
  `unsupportedDevice`, `systemAssetsUnavailable`. Every existing case was the vocabulary of
  someone who knows how a model repository is laid out (`notAHuggingFaceRepo`,
  `variantNotFound`), and none of them fire on the developer's machine, where the device is
  supported, the disk has room and the model is cached from the last run.

### Fixed

- **`Examples/OpsGallery` no longer built.** `watch`, `watchDepth` and `scan` joined
  `CoreAI.Op` (see `coreai-doctor` above) and the gallery's three switches over the enum were
  never extended, so the app stopped compiling. The grid now renders `CoreAI.Op.gallery` —
  everything except the streaming ops, which need a camera screen rather than a Run button and
  have their own examples — and the switches cover them explicitly, so the next streaming op
  cannot silently add a card whose button cannot work.

- **Every catalog VLM failed to load on iOS.** An iOS bundle built AOT holds one
  `*.aimodelc` directory and no `.aimodel`. `KitVisionModel` looked for `.aimodel` alone,
  found nothing, and fell back to a conventional `<name>.aimodel` — handing the runtime the
  path of a file that was never published (`Asset … is malformed: Missing hash file`). The
  only VLM that ran on a phone was Apple's own `SystemLanguageModel`.

  The same resolver had been written five times across the kit, and three copies were wrong:
  the ASR and audio encoders carried the identical fallback, and `KitDocReader` did not know
  `.aimodelc` at all. Those three had no iOS AOT bundle published yet, so they were waiting
  rather than working. All five now share `GraphBundle.resolve(in:)`, called inside
  `VLRuntime` / `ASRRuntime` / `AudioRuntime` so a new caller cannot miss it. AOT still wins
  over JIT when a bundle carries both — picking JIT pays on-device specialization every cold
  start, which is the cost the AOT build exists to remove.

- **A supported language in an unsupported region no longer hides transcription.** A device
  set to English-in-Japan reports `en_JP`, which is in nobody's supported-locale list, while
  ten English locales sit installed — strict matching declared the feature unsupported on a
  machine where it plainly worked. Resolution now falls back to the language, preferring the
  requested region, then the language's likely region via ICU (`en` → `en_US`), then anything
  installed. A language Apple genuinely cannot do is still refused rather than silently
  swapped for another. Found the first time this ran on a real machine.

### Changed

- **Transcription runs on Apple's on-device transcriber by default, at no download cost.**
  `CoreAI.transcribe` used to pull Whisper — 3.2 GB on an iPhone — for a capability iOS 27
  ships in `SpeechAnalyzer` + `SpeechTranscriber`, with OS-managed locale assets shared
  across apps. This package's own porting contract has a gate for exactly that ("Apple's
  stock stack does not already ship this capability. If it does, stop") and speech-to-text
  was the clearest case of it in the catalog. Measured on this machine: 45 supported locales,
  ten already installed, a 3.9 s clip transcribed in 0.18 s.

  `options: .model("whisper-large-v3-turbo")` opts back in, for a locale Apple lacks on the
  device in hand, behaviour that must not change under an OS update, or an offline guarantee.

- **`CoreAI.transcribeMeeting` is now 238 MB rather than 3.4 GB.** Who spoke when is the one
  speech capability Apple ships nothing for — `Speech.framework` has no speaker API at all —
  so Sortformer is a real download and the transcription it is paired with is free. The new
  `SpeechToText` protocol is the seam: `SystemTranscriber` and `KitTranscriber` are
  interchangeable, and `MeetingTranscriber(asr:)` takes either.

  Text-to-speech is deliberately **not** changed. Apple's voices are free but cannot be
  cloned, so the catalog TTS models still do something the system cannot, and defaulting them
  away would leave a wrapper with no reason to exist.

### Added

- **`VoiceActivityDetector`** — where speech starts and stops, which the speech design calls
  the only genuinely new component behind `listen()`. Everything else in the live speech path
  is composition of models that exist; deciding that a pause ended an utterance is not
  something a model does, and Apple's nearest offering (`SNClassifySoundRequest`) is a
  classifier over second-long windows, not an endpointer. Energy against an adaptive noise
  floor, with hysteresis, a hangover across stop consonants, and `minimumSilence` exposed
  because it is the latency choice and there is no correct value for it. No model, no
  dependency. `segments(in:)` is useful with no microphone in sight: it cuts a two-hour
  recording at pauses, which is how you feed a model whose window is thirty seconds.

  Two things the tests changed. `minimumSpeech` was being applied to the *padded* clip, so a
  40 ms click became 440 ms of "speech" and passed the filter that exists to reject it — the
  padding is for the model's benefit and must not decide what counts. And an utterance could
  stay open indefinitely: an energy detector cannot tell a fan from a voice, so a step in room
  level held one open forever and what eventually reached the model was longer than its
  window. `maximumSpeech` bounds it, splitting mid-word rather than handing over a clip
  nothing can take.

- **`KitTracker`** — detections in, stable identities out. A detector is stateless by
  construction, so "is that the same person as last frame" is a question no model answers and
  Apple ships nothing for; every counting, dwell-time or follow-the-object feature needs it
  and rebuilds it. Hungarian association (optimal, not greedy — greedy swaps identities
  exactly when two objects cross), constant-velocity prediction against real elapsed time,
  and a second association pass over low-confidence detections so a partly-occluded object
  keeps its id. No model, no framework, 18 tests.

  Two bugs the tests caught, both of which would have shipped: assignment crashed whenever
  there were more tracks than detections — which is every frame where something leaves — and
  IoU-only association fell apart at low frame rates. The second one matters most: box
  overlap between consecutive frames drops from 0.82 at 30 fps to 0.25 at 5 fps for the same
  motion, and 5 fps is what this package's own thermal governor produces on a hot phone. It
  worked on the desk and would have assigned a new id to every object in the user's hand.
  Association now falls back to centre distance, gated by how far the object could actually
  have travelled in the elapsed time.

- **`CoreAI.watch()` / `watchDepth()` — the camera as an op.** `CameraFeed` has vended frames
  since the beginning and no op consumed them, so every live example wrote its own two-stage
  task pipeline, stale-frame policy and stats window. That loop is now `LivePipeline`
  (CoreAIKitCore, Foundation only) with `LiveVision` over it, and `CoreAI.watch()` on top:
  detections per frame, normalized boxes, `result.stats` carrying *measured* frame rate,
  median latency, dropped frames and thermal state. Attach an `AVCaptureVideoPreviewLayer`
  to `watch.captureSession` and the preview costs nothing.

- **Thermal governor, on by default.** A sustained camera-plus-model loop is the hottest
  thing an app can do on a phone. `LiveGovernor` halves the target frame rate at a
  `.serious` thermal state and quarters it at `.critical` — `thermalBackoff: 1` opts out,
  which is appropriate only for a bench run.

- **Event triggers — `CoreAI.watch(for:)`.** A small detector runs continuously and decides;
  the expensive model runs on the frames that matter. `.label("person")`, `.anything()`, or
  `.when { … }`, each carrying a cooldown, because a predicate over a live stream is true for
  as long as the object is in shot. Yields a rendered `CGImage` only when it fires.

- **`KitDetector` real-time path** — `prepare(_:)` / `detect(_:)` over a 32BGRA capture
  buffer, plus `inputSize`. `Examples/DetectCamera` hand-wrote an enum to put RF-DETR and
  YOLOX behind one prepare/detect surface; that abstraction now lives in the package where
  it belongs.

- **`CoreAI.scan(videoAt:)` — a video file as a timeline.** `recognizeAction` answers one
  question about a whole clip; an app holding an hour of footage usually wants to know
  *where*. `scan` samples, runs a model per sample, and stamps the results; `scan(videoAt:for:)`
  is the offline twin of `watch(for:)`, with the cooldown counted in video time. Unlike the
  live path a scan drops nothing — it was asked for a specific set of samples and delivers
  all of them.

- **`VideoFile.stream` picks its reader from the sample rate.** Seeking costs per sample,
  sequential decode costs per clip, and the two cross over near one sample per second of
  30 fps source. Measured on an M4 Max over a 60 s clip: at 15 samples/s sequential is
  **17× faster** (0.48 s vs 8.20 s), at 0.1 samples/s seeking is **4.2× faster** (0.11 s vs
  0.47 s). `.automatic` chooses; `.seeking` / `.sequential` override. The sequential path
  rides OS 27's `AVAssetReader.outputProvider`, so it suspends rather than blocking a thread.

- **Scene-change sampling.** `minimumChange` skips frames too similar to the last one kept
  (mean absolute difference on a 32×32 grey thumbnail). On an 8 s clip that is a slow zoom
  over one photo, 2 samples/s runs the detector 16 times and `--changes` runs it once.

- **`Examples/LiveCamera`** — the four live tasks as four tabs on an iPhone, with the
  measured stats and the thermal governor visible on screen, plus `swift run live-cli` for
  the offline half (video scan and the preprocessing benchmark) with no device.

### Changed

- **Parakeet is no longer described as something Apple does not have.** `apple/coreai-models`
  merged its own Parakeet TDT 0.6B v3 export on 2026-08-07 (#136) and live streaming over it
  on 08-21 (#184), in a package that builds for iOS as well as macOS. Three places here —
  `docs/TASK_MAP.md`, `docs/SPEECH_API.md` and `Examples/Transcribe/README.md` — argued from
  a macOS-only Parakeet, and one of them called an iOS port "the cheapest high-value work on
  the map". Corrected in place with the date, rather than deleted: the catalog entry is
  still a macOS-only bundle and that is still worth saying out loud. Kokoro is the half of
  that argument that survives.

### Fixed

- **0.3.0 does not compile against the current Xcode 27 SDK; this release does.**
  FoundationModels renamed `LanguageModelCapabilities.init(capabilities:)` to `init(_:)`
  between Xcode 27 beta 3 and beta 5, which is five call sites here and one in the model
  fork. `docs/STABILITY.md` tells adopters to depend on a tag because shipping apps depend
  on this package — so between 2026-08-16 and today, the documented way to adopt CoreAIKit
  was the one way that failed, and it failed at compile time with an error naming Apple's
  type rather than anything of ours. `main` has been buildable since; nothing was tagged.
  If you are pinned to `from: "0.3.0"`, move to `0.4.0`.

- **Three examples were resolving Apple's package, not the patched fork.** `DocChat`,
  `FMToolDemo` and `GuidedDemo` carried a `Package.resolved` pinning
  `apple/coreai-models` 0.1.0 — a lockfile from before the fork existed. Every example
  depends on the kit by path, so the kit's own `exact:` requirement won them back on the
  first resolve; nobody had run one. All 25 lockfiles now record `0.2.2-zoo`.

- **CI can no longer pass by pinning an Xcode nobody uses.** Every workflow checked that
  `$DEVELOPER_DIR` was a directory and nothing else. At GA that check stops meaning
  anything: the release Xcode installs alongside the beta, the beta's folder keeps
  existing, and the gates keep publishing green for an SDK no shipping app is built with.
  `.xcode-pin` now names path *and* ProductBuildVersion in one place, and
  `scripts/check-xcode-pin.sh` refuses to run the job unless the installed build is the
  one the pin claims and no release build of the same Xcode train has appeared beside it.

- **Live depth no longer renders a bitmap per frame.** `LiveVision.depth` fed the estimator
  through `CIContext.createCGImage`; it now takes the capture buffer directly through the new
  `PixelBufferPreprocessor` (vImage scale + vDSP channel split, scratch reused). Measured on
  an M4 Max, 640×480 → 224², release build: **0.13 ms against 0.78 ms**, about 6×. The two
  paths agree bit-for-bit on flat colour, so this is not a change in what the model sees —
  only in what it costs to hand it over. `DepthEstimator` gains the matching
  `prepare(_:)` / `estimateDepth(_:)` real-time pair, and `ObjectDetector`'s previously
  private fast path is now the shared implementation.

- **Op models are now evictable.** `OpModels` and its six siblings cached every load and
  never released one, so an app calling three ops in sequence kept three models resident and
  was jetsammed on a phone — the capacity planning the op layer exists to remove. All
  thirteen caches now share `ResidentCache`, admitting loads through a process-wide
  `ModelResidency`: least-recently-used models are dropped to make room, a model an op is
  currently running on is never dropped, memory pressure drops everything idle, and a
  re-load after eviction is a cache miss rather than an error. `CoreAI.evictModels()` and
  `CoreAI.residentModels()` expose it.

## [0.3.0] — 2026-07-28

### Added

- **iOS dynamic-KV guard** — the engine (coreai-models `0.2.1-zoo`) now caps a pipelined
  turn's KV pre-grow at capacity 1024 on iOS for dynamically-sized-KV bundles: the on-device
  compiler miscompiles those specializations at seq ≥2048 (corrupt output from token 1).
  ChatDemo additionally clamps `maxResponseTokens` to 896 on iOS as belt-and-suspenders.
  Tracked in [#5](https://github.com/john-rocky/coreai-kit/issues/5); upstream
  apple/coreai-models#124. Both guards come out when the compiler fix lands.

- **Nanbeige4.2 3B** (`nanbeige4.2-3b`) — chat, the catalog's **first community-contributed
  model**: ported and published by [@ukint-vs](https://github.com/ukint-vs)
  ([zoo PR #6](https://github.com/john-rocky/coreai-model-zoo/pull/6)), served from the
  contributor's HF repo at a pinned revision. A recurrent Llama — 22 physical blocks execute
  twice per token (44 KV-cache layers) — int8, 4.6 GB, `thinking` chat template. Device-gated
  on iPhone 17 Pro: token-exact vs the fp32 oracle (24/24 ×2 runs), 8.5 prefill / 6.4 decode
  tok/s settled (two-pass models pay ~2× weight traffic per token; Mac M4 Max: 57 tok/s).

- **`KitSeparator`** — music source separation (Mel-Band RoFormer, Kim Vocal): a song in, a
  vocals stem and an instrumental stem out. `separate(_:)` on a decoded stereo mix or
  `separate(contentsOf:)` on any file AVFoundation reads. New catalog kind `separation`
  (`melband-roformer-vocal`). iPhone 17 Pro: an 8 s chunk in 1.23 s (~6.5x real-time).
- **`KitDialogue`** — multi-speaker / dialogue text-to-speech (VibeVoice-Realtime-0.5B), the first
  kit API that performs a *script*: `perform("Speaker 1: …\nSpeaker 2: …")` renders each turn from
  its own voice preset and concatenates them. 25 packaged voices, free text (Qwen2.5 tokenizer +
  mmapped fp16 embedding table — no torch, no 272 MB read). `KitSpeaker(catalog:)` also accepts
  the id and speaks one line in the default voice. Pairs with `KitDiarizer` for a
  generate → diarize loop.
- `AudioFile.pcmStereo(_:sampleRate:)` — decode any audio file to stereo at a chosen rate (the
  separation models need the full band, not the 16 kHz speech downmix).
- `StatefulGraphModel.seedState(keys:values:prefillLength:)` — seed a decode bundle's KV cache from
  an **external** prefill (a voice prompt, a cached prefix) instead of replaying it.

- **[`SECURITY.md`](SECURITY.md)** — the trust boundary written down: two hosts (GitHub raw for
  the catalog, Hugging Face for the weights), revision pins as the integrity mechanism, and the
  parts that are absent — `catalog.json` is unsigned, downloads carry no independent checksum
  manifest, bundles are not code-signed. Includes the escape hatch for production apps:
  `ModelCatalog.load(from:)` takes a URL, so you can host the catalog yourself.

- **[`AGENTS.md`](AGENTS.md)** — the contract for coding agents building on the kit: which layer
  to reach for (Apple's Foundation Models first), the catalog as data to read rather than guess
  at, the failures that only appear on a real device, and an accurate statement of what
  "verified" covers.

### Fixed

- **The offline fallback catalog resolved unpinned revisions.** `ModelCatalog.load()` falls back
  to the compiled-in `ModelCatalog.builtin` when the network fetch of `catalog.json` fails, and
  that literal carried no revision pins — while `CatalogEntry.modelID(path:)` resolves
  `revision ?? "main"`. A network failure therefore downgraded a shipped app from the exact bytes
  that were gated to whatever the model repository's `main` branch held at that moment, which is
  the opposite of what the catalog documents. Pins are now generated from `catalog.json` into
  `BuiltinPins.swift` and overlaid onto the literal; CI fails if the two drift, and
  `BuiltinPinsTests` fails if any entry reaches `builtin` without a pin. **Apps pinned to 0.2.0
  or earlier are affected** — the fallback path is the one that matters here, so an app that has
  never seen a catalog fetch failure has never hit it.

## [0.2.0] — 2026-07-10

### Added

- **Catalog revision pinning.** Every `catalog.json` entry now carries a `revision`
  (a Hugging Face commit hash), and every `(catalog:)` initializer downloads from
  exactly that revision — including multi-bundle models (VL towers, TTS glue, OCR
  assets, Gemma PLE tables, ASR encoder pairs). A push to a model repo can no longer
  change what apps receive; pins are bumped deliberately by re-running
  `scripts/pin-catalog.py` and committing the catalog change.
- `CatalogEntry.revision`, `CatalogEntry.modelID(path:)`, and `pinned(_:)` on
  `ModelID`, `GemmaModelID`, and `VLModelID`. Older catalogs without pins keep
  resolving `main`; older package versions ignore the new field — the change is
  backward and forward compatible.
- `scripts/pin-catalog.py` — re-pins all entries to each repo's current head
  (`--check` verifies every entry is pinned and reports drift, for CI).
- CI: build + unit tests on every push/PR, plus a nightly gate that fetches the live
  catalog, downloads a pinned model, and generates on the GPU end-to-end
  (self-hosted runner, macOS 27 beta + Xcode 27 beta).

### Fixed

- macOS build with current Xcode 27 betas: `os_proc_available_memory()` is now
  compiled only on iOS — the newer SDK marks it unavailable on macOS, which broke
  `swift build` for Mac consumers. Semantics are unchanged (macOS always owned
  tables).
- `catalog.json` / built-in snapshot drift: `nemotron-3.5-asr-streaming-0.6b` was
  missing from the built-in snapshot, while `mineru2.5-pro`, `glm-ocr`, and TimesFM's
  `static-shape` engine hint were missing from the shipped `catalog.json`. The sync
  test now pinpoints per-entry drift and requires every shipped entry to carry a pin.

### Changed

- `KitASRModel`, `KitWhisperModel`, `KitParakeetModel`, and `KitForecaster`
  `(catalog:)` initializers now consult the live catalog like every other surface, so
  unknown ids and wrong-platform requests fail with the same clear, early errors.
- First run on 0.2.0 re-downloads models once: pinned bundles cache under their
  revision (`<repo>/<revision>/<variant>`) instead of `main`.

## [0.1.0] — 2026-07-07

Initial tagged release: `ModelStore` + `ModelCatalog`, `ChatSession` (streaming,
stats, guided generation), FoundationModels providers (text / VL / Gemma), vision
pipelines (CLIP, depth, detection, super-resolution, video), embeddings + retrieval,
ASR / TTS / diarization / OCR / audio-QA / diffusion-LM / forecasting surfaces, and
SwiftUI components.
