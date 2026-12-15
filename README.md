# LipScope

Review spoken English from silent video on Windows. LipScope follows a speaker’s mouth, generates a draft transcript from visual motion, and lets you replay and correct each caption before exporting it.

**[Download LipScope for Windows x64](https://github.com/sonnylough/LipScope/releases/latest/download/LipScope-Windows-x64.zip)** · [Release notes](https://github.com/sonnylough/LipScope/releases/latest) · [Quick start](Quick%20start.txt)

![LipScope’s 16:9 workspace with the transcript, mouth detail and motion timeline](docs/preview.png)

The desktop layout and video preview use a 16:9 frame. Portrait and square videos keep their original proportions. Narrow windows place the analysis panel below the preview.

## Open the app

1. Download **LipScope-Windows-x64.zip** from Releases and choose **Extract All**. Use a short, writable folder path.
2. Double-click **LipScope.exe** inside the extracted folder. Keep the folders together.
3. Read the [model terms](https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx#licence-and-attribution). If you agree and your use is non-commercial research, select **Agree and install**. The first launch downloads approximately 385 MB from PyPI, Google and Hugging Face. Setup checks each SHA-256 digest before use.
4. Select **Import video**, then **Analyze video**. For a group, set the time range first and use **Auto speaker** to click a face at the start of the shot.
5. Click a line to replay it. Compare the three ranked readings, click one to use it, or edit the wording and times with the pencil. Export SRT subtitles for your selected text or TXT and JSON for the alternatives.

## Inspect the speaker’s movements

After analysis, open **Behavior**. The timeline zooms to your selection and marks observations above the lip motion graph. Filter by region and click a movement to pause at the relevant frame. Step through adjacent frames with the arrow keys. Open **Frame data** to see the measurements and units for both sides of the face.

The app estimates head rotation, blink candidates, eyebrow height, lip opening, mouth corner movement and chin displacement. The head angles use a generic face model and an uncalibrated camera. Eye and mouth gaps are percentages of the respective widths. Brow, corner and chin measurements use the distance between the outer eye corners. Left and right refer to the screen. Changes in camera position or partial obstruction can look like movement.

Include the upper body to see shoulder tilt and wrist paths. Torso measurements require visible hips. The tracker checks body landmarks against the selected face and links hands through the arms. The body overlay uses a matched sample within two preview frames. Missing values appear as dashes. Body samples are about 0.16 seconds apart. **Export → Motion by frame** saves the measured samples in CSV with blank cells for missing values. **Analysis data** saves the observation log and landmarks in JSON.

These observations describe timing and visible geometry. A movement cannot establish a person's intent, truthfulness or exact words. The speech model ranks readings independently of gesture estimates.

## Compare a proposed reading

Use **Full video** to select one utterance (0.4 to 14 seconds), then use **Auto speaker** to mark the intended face. Click **Compare expert** and type an English phrase. Export earlier edits first. The comparison replaces the previous analysis.

The independent search runs before the supplied words are scored. The comparison uses the same visual frames for both, merges matching readings, and reranks the combined list. Click **View comparison** to reopen it. TXT and JSON exports include the result.

Check the interval and tracked frame count. If tracking breaks, the model uses the longest usable stretch. A short fragment can outscore a full sentence because the beginning or end is missing. In a test on a short reference clip, even the reference transcript received less than 0.1% of the relative weight. Rankings alone cannot confirm or disprove a statement.

## Check what supports a reading

Select **Evidence** after analysis. Choose an interval and a proposed reading. **Word review** lets you pause on the frame where the model places each word when constrained to fit the supplied text. This is a review point. The model can place a word even if it was never spoken. A token may be a whole word or just one part of it.

- **Frame check** ranks a single text token against other text tokens at its alignment point. A blank means the model favored emitting no new text at that time. Blanks occur during speech too.
- **Keep vs. omit** compares the complete reading with the same token sequence minus the selected word. A positive difference in natural log scores favors keeping the word. A negative one favors omitting it. Shorter sequences can have an advantage even if the original wording was correct.
- **Stability** reports how often the leading reading remains first when the input changes. For selections up to 14 seconds, the app runs the original input, two small changes in crop scale and, where enough frames remain, two trims of up to 0.12 seconds. Each run uses the same underlying footage. The model ranking can change after recompression. Repeated agreement cannot establish accuracy.

Longer selections use a single pass on each original AI lead. Rerun a short selection to inspect the other candidates. TXT and JSON include the evidence for the original hypotheses, even after manual caption edits.

## What the percentages mean

LipScope compares up to three distinct English readings for each detected phrase. It uses CTC prefix beam search, scores the retained token sequences over possible frame alignments, and normalizes their weights over the displayed alternatives. A 70% share means that reading received 70% of the weight among the choices shown. It does not imply a 70% chance the speaker said it. There may be other readings outside the list. Clips with no usable face, too little motion or no supported words can return fewer options or a diagnostic message.

The ZIP includes an embedded Python runtime. Use Windows x64 with Edge or Chrome, the .NET Framework and the [Microsoft Visual C++ x64 runtime](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist). Allow about 1.5 GB of free space for setup plus room for temporary video copies. The launcher is unsigned. Check the release checksum and source before running it.

## What the model can tell you

Use a steady, well-lit close-up with unobstructed lips, preferably at 25 fps or higher. LipScope uses a silent 25 fps working copy. No audio enters the speech model. After setup, analysis runs on your CPU without an API key. The interface uses a private loopback address. Video files stay on your computer.

**Treat every line as a guess.** Visually similar sounds, profile views and camera cuts can produce missing or invented words. Dotted words flag weaker model signals. Visibility describes image quality. Check important wording against independent evidence. Only analyze footage you have permission to use.

## Build the Windows ZIP

Run `./build.ps1` in PowerShell from a clean checkout on 64-bit Windows with the .NET Framework C# compiler. The script downloads the pinned Python embeddable archive from python.org, verifies its hash, compiles the launcher, and writes the release ZIP to a new directory under `dist`. The component URLs and hashes are in [app/components.json](app/components.json). The source archive requires a build. For a ready-to-run copy, use the Windows download above.

## Models and dependencies

The [Auto-AVSR](https://github.com/mpc001/auto_avsr) English visual model by Ma et al. uses the [int8 ONNX conversion by eschmechel](https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx). Its LRS3 weights are restricted to **non-commercial research**. Setup obtains the weights from the publisher. They are excluded from this repository and the release archive.

Tracking uses [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) and the pose and hand models in the pinned MediaPipe package. The app uses OpenCV, ONNX Runtime, NumPy and the FFmpeg executable supplied by [imageio-ffmpeg](https://pypi.org/project/imageio-ffmpeg/0.6.0/). Licenses and notices accompany the downloaded packages. [Lucide icon notices](web/lucide-license.txt) are included.

