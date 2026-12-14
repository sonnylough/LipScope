# LipScope

Review spoken English from silent video on Windows. LipScope follows a speaker’s mouth, generates a draft transcript from visual motion, and lets you replay and correct each caption before exporting it.

**[Download LipScope for Windows x64](https://github.com/sonnylough/LipScope/releases/latest/download/LipScope-Windows-x64.zip)** · [Release notes](https://github.com/sonnylough/LipScope/releases/latest) · [Quick start](Quick%20start.txt)

![LipScope's local video workspace with the transcript, mouth detail and motion timeline](docs/preview.png)

## Open the app

1. Download **LipScope-Windows-x64.zip** from Releases and choose **Extract All**. Use a short, writable folder path.
2. Double-click **LipScope.exe** inside the extracted folder. Keep the folders together.
3. Read the [model terms](https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx#licence-and-attribution). If you agree and your use is non-commercial research, select **Agree and install**. The first launch downloads approximately 385 MB from PyPI, Google and Hugging Face. Setup checks each SHA-256 digest before use.
4. Select **Import video**, then **Analyze video**. For a group, set the time range first and use **Auto speaker** to click a face at the start of the shot.
5. Click a line to replay it. Compare the three ranked readings, click one to use it, or edit the wording and times with the pencil. Export SRT subtitles for your selected text or TXT and JSON for the alternatives.

## Compare a proposed reading

Use **Full video** to select one utterance (0.4 to 14 seconds), then use **Auto speaker** to mark the intended face. Click **Compare expert** and type an English phrase. Export earlier edits first. The comparison replaces the previous analysis.

The independent search runs before the supplied words are scored. The comparison uses the same visual frames for both, merges matching readings, and reranks the combined list. Click **View comparison** to reopen it. TXT and JSON exports include the result.

Check the interval and tracked frame count. If tracking breaks, the model uses the longest usable stretch. A short fragment can outscore a full sentence because the beginning or end is missing. In a test on a short reference clip, even the reference transcript received less than 0.1% of the relative weight. Rankings alone cannot confirm or disprove a statement.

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

Face tracking uses [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker). The app uses OpenCV, ONNX Runtime, NumPy and the FFmpeg executable supplied by [imageio-ffmpeg](https://pypi.org/project/imageio-ffmpeg/0.6.0/). Licenses and notices accompany the downloaded packages. [Lucide icon notices](web/lucide-license.txt) are included.

