# EEG Seizure Detection

A seizure detector for children with epilepsy. It reads raw scalp EEG, the
electrical activity of the brain recorded from electrodes on the head, and
raises an alarm when a seizure starts. It is tested the way clinical papers
test detectors: on recordings it never saw, scored by seizures caught, false
alarms per day and seconds to alarm, with exact confidence intervals.

**See it work:** https://rs-r06.github.io/EEG-Seizure-Detection/ plays back
real EEG with the doctors' seizure marking and the moment the alarm fired.

**How this was built:** I wrote this with Claude, Anthropic's AI assistant,
as a learning project. Claude wrote the first version of the code, tests and
this README. Every number below comes from running that code. This is not a
medical device.

![18 channels of EEG around a seizure, with the alarm 9 seconds after onset](results/eeg_onset.png)

## Who it is for

People learning biomedical signal processing or medical machine learning, and
anyone who wants to see a health model evaluated with the statistics it
needs: small samples, dependent data and a clear test against chance.

## Results

Five patients, 51 recordings, 61.7 hours of EEG, 31 seizures. Every number is
on held-out recordings.

| Detector | Seizures caught (95% CI) | False alarms per 24 h (95% CI) | Median seconds to alarm (95% CI) | Window AUC (95% CI) |
|---|---|---|---|---|
| Line-length rule | 4 / 31, 13% (4 to 30%) | 2.39 (0.88 to 5.20) | 38.5 (13 to 66) | 0.894 (0.845 to 0.938) |
| Logistic regression | 29 / 31, 94% (79 to 99%) | 1.99 (0.65 to 4.64) | 6.0 (5 to 7) | 0.997 (0.996 to 0.999) |
| **Boosted trees** | **31 / 31, 100% (89 to 100%)** | **0.80 (0.10 to 2.88)** | **5.0 (4 to 6)** | 0.997 (0.996 to 0.999) |

The boosted trees caught every seizure, usually within 5 seconds of the onset
the doctors marked, with 2 false alarms in 60.3 hours of normal EEG.

What the statistics say, and do not say:

- **Far better than chance.** Keep the trees' real alarms but move each
  seizure to a random time in its recording, and on average 3.4% of seizures
  get "caught" by luck. None of 1,000 such shuffles came near the real 100%
  (p of about 0.001, the smallest a test with 1,000 shuffles can give). Both
  other detectors also beat chance at the same level.
- **Learning beats the simple rule clearly.** The trees caught 27 seizures the
  line-length rule missed and the rule caught none the trees missed (exact
  McNemar test, p = 6 x 10^-8 after Holm correction for four tests).
- **Trees against logistic regression is not settled.** The trees caught 2
  seizures logistic regression missed, and had 2 false alarms against 5. With
  31 seizures neither difference is significant (p = 0.91 for both after
  Holm correction). The honest summary is that both learned detectors work
  well and this data cannot rank them.
- **The false alarm target was 1 per 24 hours.** The trees met it on the test
  data (0.80), but its 95% interval runs up to 2.88, because 60 hours holds
  very few false alarms to count. Logistic regression missed it (1.99): a
  threshold tuned on training recordings does not always carry over.

![False alarms against seizures caught](results/tradeoff.png)

![Results by patient with exact intervals](results/patients.png)

## How to run it

```bash
pip install -r requirements.txt
python run.py
pytest
```

The first run downloads 2.5 GB of EEG from PhysioNet (from its Amazon mirror,
which is faster) and takes about 25 minutes on a laptop. `python run.py
--reuse` skips the training and reuses the saved detector outputs; the
statistics and charts then take about 9 minutes.

## Data

[CHB-MIT Scalp EEG Database](https://physionet.org/content/chbmit/1.0.0/)
(Shoeb, 2009), from Boston Children's Hospital on PhysioNet, under the Open
Data Commons Attribution licence. It holds long recordings of children with
hard-to-treat epilepsy, with every seizure's start and end marked by experts.

This project uses patients chb01, chb03, chb05, chb08 and chb10: those with at
least five seizures and the same electrode layout throughout. It takes every
recording with a seizure and four seizure-free recordings per patient, drawn
at random with a fixed seed. The EEG excerpts in `docs/data/` come from this
database.

## How it works

### 1. Reading the files (`seizure/edf.py`)

The recordings are in EDF, the standard file format for biosignals. The
reader is written from the specification rather than taken from a library: it
parses the fixed-width header and converts the 16-bit samples to microvolts
with each channel's scaling, $x = (d - d_{min}) \frac{p_{max} - p_{min}}{d_{max} - d_{min}} + p_{min}$.
A test writes a file and reads it back.

### 2. Signal processing (`seizure/features.py`)

- **Filtering:** a 4th order Butterworth band-pass from 0.5 to 40 Hz and a 60
  Hz notch for US mains hum. Both are causal, so each output uses only the
  past, as a live bedside device would have to.
- **Windows:** 2 seconds long, one every second, on 18 channels of the
  standard bipolar "double banana" montage.
- **Power spectrum:** Welch's method, written out and checked against SciPy
  to 10 decimal places: 1-second Hann-tapered segments with 50% overlap,
  $P(f) = \frac{1}{K} \sum_k \frac{|\mathrm{FFT}(w \cdot x_k)(f)|^2}{f_s \sum w^2}$,
  doubled for positive frequencies. A test confirms Parseval's theorem: the
  spectrum integrates to the signal's variance.
- **Measures per channel (11, so 198 per window):** total power, the share in
  the delta, theta, alpha, beta and gamma bands, line length
  $\frac{1}{N-1}\sum |x_{t+1} - x_t|$ (Esteller et al., 2001), Hjorth mobility
  $\sqrt{\mathrm{var}(x') / \mathrm{var}(x)}$ and complexity (Hjorth, 1970),
  spectral entropy and the 90% spectral edge frequency.

![Spectrogram of one channel around a seizure](results/spectrogram.png)

### 3. Detectors (`seizure/detect.py`)

One detector per patient, because seizures differ a great deal between
children but look alike within one child (Shoeb and Guttag, 2010).

- **Line-length rule:** the largest line-length z-score across channels. No
  learning beyond the patient's normal level. A classic baseline.
- **Logistic regression** on the 198 standardised measures, weighted for the
  rarity of seizure windows.
- **Gradient boosted trees** (scikit-learn), also weighted.

Window scores are averaged over the last 5 seconds. An alarm fires when that
average crosses the threshold, and alarms less than 60 seconds apart count as
one.

### 4. Evaluation without peeking (`seizure/detect.py`, `seizure/events.py`)

- **Leave one recording out.** For each recording, the detector trains on all
  the patient's other recordings and is tested on that one.
- **Threshold chosen inside the training data.** The training recordings are
  split three ways; each third is scored by a model trained on the other two.
  The threshold is the one that catches the most seizures in those scores
  with at most 1 false alarm per 24 hours. The test recording plays no part.
- **Scored by event, with rules fixed in advance.** A seizure is caught if an
  alarm falls between 10 seconds before the marked onset and the marked end.
  Delay is measured from the marked onset. Any alarm away from every seizure
  (outside 10 s before to 60 s after) is a false alarm, counted against the
  hours of normal EEG.

### 5. Statistics (`seizure/stats.py`)

- **Exact intervals for small counts:** Clopper-Pearson for the share of
  seizures caught, Garwood (exact Poisson) for false alarms per 24 hours.
- **Bootstrap by recording, not by window.** Neighbouring windows share most
  of their samples, so treating 200,000 windows as independent would make
  every interval far too narrow. The AUC interval resamples whole recordings.
- **Surrogate test against chance:** keep the real alarms, move each seizure
  to a random time in its recording, count the "catches", repeat 1,000 times.
- **Paired comparisons:** the exact McNemar test on seizures caught by one
  detector and not the other, an exact conditional test for false alarm
  counts over the same hours, and Holm's correction for running four tests.

![Seconds from onset to alarm](results/latency.png)

## Limits

- Five children from one hospital. Patient-specific detectors need each
  patient's own past seizures to train on; this says nothing about a detector
  for a new patient.
- 60 hours of normal EEG is enough for a first estimate of false alarms, not a
  precise one, as the intervals show. Real monitoring runs for weeks.
- The seizure-free recordings are a random sample, not every hour each child
  was recorded.
- The pictures and the viewer show the first seizure of each patient. All
  numbers use every seizure.

## What I learned

[FILL IN: two or three sentences in your own words, once you have worked
through the code. For example: why the threshold is chosen inside the
training data, why the bootstrap resamples recordings and not windows, or
what the surrogate test proves.]

## Project layout

```
seizure/records.py    choose recordings, parse seizure times, download
seizure/edf.py        EDF reader and writer
seizure/features.py   filters, Welch spectrum, band powers, line length, Hjorth
seizure/dataset.py    features per recording, cached
seizure/detect.py     three detectors, nested leave-one-recording-out evaluation
seizure/events.py     smoothing, alarms, event scoring
seizure/stats.py      exact intervals, bootstrap, surrogate and paired tests
run.py                the whole study, charts, metrics.json, viewer data
docs/                 the web viewer (GitHub Pages)
tests/                23 tests: file format, signal maths, scoring, statistics, no leakage
```

## References

- Shoeb, A. (2009). Application of machine learning to epileptic seizure onset detection and treatment. PhD thesis, MIT.
- Shoeb, A. and Guttag, J. (2010). Application of machine learning to epileptic seizure detection. ICML.
- Goldberger, A. et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet. Circulation 101(23).
- Esteller, R. et al. (2001). Line length: an efficient feature for seizure onset detection. IEEE EMBS.
- Hjorth, B. (1970). EEG analysis based on time domain properties. Electroencephalography and Clinical Neurophysiology 29(3).

## Author

Rehumile Sechele, rehumiles@gmail.com
