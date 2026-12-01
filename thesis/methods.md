# Methods

> Placeholders: `[____: …]` marks information that cannot be determined from the analysis code or data and must be filled in.
> All numbers refer to the analysis run of 12 November 2026 (Stage 1 annotation of 11 November 2026).

## 2.1 Participants

Participants were people with multiple sclerosis (pwMS) and healthy controls (HC). Recruitment and data collection were carried out by [____: name/role, e.g., Ido ____, PhD student] at [____: site]. pwMS were recruited from [____: recruitment source] and were diagnosed according to [____: diagnostic criteria, e.g., McDonald ____ revision]. HC were recruited from [____: source] and matched to the pwMS group on [____: matching variables/procedure]. Inclusion criteria were [____: e.g., age range, EDSS cutoff, vision requirements]. Exclusion criteria were [____]. Disability was assessed with the Expanded Disability Status Scale (EDSS; Kurtzke, 1983) by [____: rater] [____: timing relative to testing]; EDSS in the final pwMS sample was [____: median, IQR, range]. The study was approved by [____: ethics committee, approval number], and all participants gave written informed consent.

Demographic variables (sex, age, disease duration) and scores on the additional cognitive tests (Section 2.6) were taken from the study's behavioral summary table, which is maintained by the project team.

### 2.1.1 Data inclusion and participant flow

Recordings from 152 participant folders (74 HC, 78 pwMS) were screened. Exclusions were applied at three levels: participant, recording session (three SDMT panels share one calibration), and individual panel. The exclusion stages are listed below in the order they were applied. Counts are given as HC/pwMS.

1. **Administrative.** Folders flagged as unusable by the data collectors (n = 3/0) and one participant without an SDMT recording (n = 1/0) were removed, leaving 148 eligible participants (70/78).
2. **Manual exclusion.** Five participants were excluded after visual inspection of their gaze recordings (4/1). Three HC did not engage with the task, one HC showed excessive, erratic saccadic movement, and one pwMS was expected to fail the accuracy criterion and was listed explicitly as a safeguard. [____: state whether a formal criterion was used for "did not engage".] This left 143 participants (66/77).
3. **Calibration accuracy (session level).** For each session, the accuracy of the dominant eye was taken from the last validation report before the first panel. If the average accuracy was ≥ 2.5° of visual angle, or no report was available, all three panels of that session were excluded. [____: rationale for 2.5°.] This criterion excluded 3 HC panels (1 participant) and 9 pwMS panels (2 participants).
4. **Missing data (panel level).** A panel was excluded if ≥ 10% of its samples were missing (including samples marked out of range, Section 2.3). This removed 16 HC and 47 pwMS panels. A session whose three panels all failed was logged as a whole-session exclusion.
5. **Signal-integrity checks (panel level), applied after event detection:**
   - a timestamp discontinuity > 1000 ms (1 HC panel);
   - > 80% of samples classified as saccades (none);
   - gaze never entering the legend (dictionary) region (6 HC panels, all from one participant);
   - gaze never entering the test-grid region (none);
   - gaze never falling within the displayed panel image (none).
6. **Unavailable recordings.** For 26 participants (15/11), one session (three panels) was not available for analysis, either because only one session had been recorded or because the session file did not follow the expected naming. For one HC participant neither session was available. Corrupted or empty session files excluded 2 further participants entirely. [____: decide whether to report these files as recovered or as missing.]

After these steps, 683 panels from **134 participants (62 HC, 72 pwMS)** remained. These participants form the feature dataset.

| Panels retained per participant | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| HC (n = 62) | 0 | 2 | 15 | 0 | 3 | 42 |
| pwMS (n = 72) | 2 | 2 | 12 | 3 | 5 | 48 |

Two further HC participants were excluded from all group-level statistical analyses [____: reason], giving an **analysis sample of 132 participants (60 HC, 72 pwMS)**. Sex was F/M/unknown = 38/14/8 for HC and 58/13/1 for pwMS. Age was 35.7 ± 10.1 years for HC (n = 54 with data) and 40.2 ± 10.2 years for pwMS (n = 71).

The Markov-chain scanpath analysis (Section 2.5) additionally required at least four valid panels per participant, so that a participant-level transition matrix could be estimated reliably. This removed 33 participants (17 HC, 16 pwMS) and left **101 participants (45 HC, 56 pwMS)**.

## 2.2 Task and apparatus

### 2.2.1 Symbol Digit Modalities Test

Participants performed an oral, eye-tracked version of the Symbol Digit Modalities Test (SDMT; Smith, 1982). Each SDMT panel showed a legend (key) at the top of the screen: nine abstract symbols in one row, each paired with the digit 1–9 directly below it. Beneath the legend was a test grid of 8 rows × 15 symbols. Participants said aloud the digit corresponding to each test symbol in reading order. The examiner registered each response with a key press, which was time-stamped in the eye-tracking recording. [____: confirm that key presses were entered by the examiner and what they represent.]

Each panel lasted 90 s [____: confirm the time limit]. Six panel versions were administered (labeled 0, i1, l4, a3, a5, l3). They were split across two sessions of three panels each [____: describe what differs between panel versions, how panels were assigned to sessions, the order, counterbalancing, and the interval between sessions]. The SDMT score of a panel was the number of symbols completed correctly within 90 s [____: confirm "correct" and how errors and self-corrections were handled]. Scores were recorded by the examiner and were not derived from the gaze data. A participant's SDMT score was the mean across their panels.

### 2.2.2 Eye tracking

Gaze was recorded binocularly with a Tobii Pro Spectrum eye tracker (Tobii AB, Stockholm, Sweden; firmware 2.9.0, Tobii Pro SDK 1.11) at a nominal sampling rate of 600 Hz. The achieved sampling interval was 1667 µs (median; 1st–99th percentile 1663–1669 µs), i.e., 599.9 Hz. Recording and stimulus presentation used [____: software/toolbox, e.g., Titta / PsychoPy / MATLAB Psychtoolbox, version].

Stimuli were shown on a 1920 × 1080 px display measuring 52.7 × 29.65 cm [____: monitor model]. Viewing distance was 65 cm [____: head stabilization, e.g., chin rest]. Each panel image was scaled to the full screen height and centered horizontally (945 × 1080 px on screen).

Each session began with a five-point calibration at (0.1, 0.1), (0.1, 0.9), (0.5, 0.5), (0.9, 0.1) and (0.9, 0.9), in normalized screen coordinates and random order. This was followed by a four-point validation at (0.5, 0.2), (0.2, 0.5), (0.8, 0.5) and (0.5, 0.8). Calibration was repeated when [____: operator re-calibration criterion].

For the dominant eye in the included sessions, median validation accuracy was 0.68° (IQR 0.56–1.10°) in HC and 0.73° (0.57–1.00°) in pwMS. Median precision (RMS sample-to-sample) was 0.115° (0.095–0.146°) and 0.132° (0.106–0.177°), respectively. [____: these values were computed with an earlier version of the quality pipeline and cover 623 of the 683 panels; regenerate them for the final sample if required.] Eye dominance was determined by [____: method].

## 2.3 Preprocessing

All analyses used the gaze signal of the participant's dominant eye. A preliminary analysis showed that the dominant eye was not reliably the better-calibrated one. Data from each session were divided into the three panel windows using the panel-onset and panel-end messages in the recording.

**Out-of-range samples.** Gaze samples outside the screen horizontally (x < 0 or x > 1, normalized) were set to missing. Vertically, samples were kept up to 0.15 screen heights above the top edge, because the legend lies at the top of the screen. Samples below the bottom edge were set to missing.

**Spike removal.** Single-sample spikes were removed separately for each axis. A sample was set to missing if the absolute sample-to-sample displacement leading to it exceeded the mean plus 8 SD of all displacements in the panel.

**Interpolation.** Missing samples were then filled by linear interpolation. Interpolated samples were flagged, and these flags were used to exclude unreliable fixations from the dispersion measures (Section 2.4). [____: rationale for interpolating without a maximum gap length.]

**Event detection.** Eye-movement events were classified with gazeNET, a deep-learning event detector (Zemblys, Niehorster & Holmqvist, 2019) [____: state whether the published pre-trained weights were used, and their training sampling rate]. Each sample was labeled as fixation, saccade or post-saccadic oscillation (PSO; Zemblys, Niehorster, Komogortsev & Holmqvist, 2018).

- **Input.** gazeNET received sample-to-sample gaze displacement in degrees of visual angle at the native 600 Hz, without resampling. Displacements were computed with a fixed 65 cm viewing distance. Training-time noise augmentation was disabled at inference (Zemblys et al., 2019).
- **Merging fixations.** gazeNET has no fixation-merging step. Adjacent fixations were therefore merged when they were separated by ≤ 75 ms and their mean positions differed by ≤ 0.5°, following the defaults of the Tobii I-VT filter (Olsen, 2012; Komogortsev et al., 2010).
- **Duration thresholds.** No minimum fixation or saccade duration was imposed.

**Vertical drift correction.** Validation showed a participant- and panel-specific vertical offset of gaze in the legend area at the top of the screen. Left uncorrected, this offset would bias the assignment of gaze to the legend region. A whole-legend correction was therefore applied to each panel:

1. Fixations were identified in the legend area (gaze above 22.5% of screen height).
2. Fixations whose mean vertical position deviated by more than 3 SD from the panel mean were discarded.
3. The vertical offset was computed as the difference between the mean position of the remaining legend fixations and the vertical center of the legend's digit row.
4. This offset was subtracted from all samples in the legend area. Horizontal positions and samples below the legend area were unchanged.

All trial-, search- and transition-based measures were computed from the corrected signal. Event-duration and PSO measures were computed from the uncorrected signal. [____: report the distribution of the correction magnitude.]

## 2.4 Regions of interest, trial segmentation and gaze features

### 2.4.1 Regions of interest

ROIs were derived automatically from each panel image by contour detection of the symbol boxes (OpenCV). Each panel yielded 138 rectangular ROIs:

- 9 legend symbols;
- 9 legend digits;
- 120 test-grid symbols (8 rows × 15 columns).

Each ROI spanned half the gap to its horizontal neighbors. Vertically it was extended to twice the half-height of the detected box: upward for the legend symbol row, downward for the legend digit row, and in both directions for test-grid symbols. This compensates for the larger vertical error of the gaze signal. A fixation was assigned to an ROI if its centroid fell inside the ROI rectangle.

The screen was divided vertically into three zones:

- the **legend region**: gaze above 18.43% of screen height, which corresponds to the lower edge of the legend digit ROIs;
- the **test region**: below 22%;
- a **buffer** between them.

### 2.4.2 Fixations, searches and trials

Fixations were formed from consecutive fixation-labeled samples and ended by a saccade. Their position was defined as the centroid of their samples.

**Searches.** A *search* was a run of consecutive fixations in the legend region. It began with the first fixation above the legend boundary and ended with the first fixation inside the test region. Fixations in the buffer zone neither extended nor ended a search, so that small noise excursions did not split one search into two.

**Mapping search fixations to the legend.** Each search fixation was mapped to a legend item: first by ROI containment and, failing that, by the legend ROI containing most of its raw samples. Because each legend symbol and the digit below it carry the same value, both were mapped to that value (1–9). The *cleaned* search sequence removed unmapped fixations and consecutive repetitions of the same value.

**Trials.** Trials were defined by the examiner's response key presses. The target of trial *i* was the test-grid symbol answered at press *i*. The first two and last two presses of each panel were discarded [____: rationale]. Each trial was assigned:

- the searches that contained its response time or occurred between its response and the next one;
- its *relevant fixations*: fixations on its target ROI within the trial window.

### 2.4.3 Features

Features were computed per trial, aggregated to panels, and then aggregated to participants. For trial-level measures, the participant mean and SD were computed over all trials pooled across panels. For event-level oculomotor measures, panel means were computed first, and the participant value was the mean (and SD) of the panel means.

Each feature was assigned a priori to one or more of the three hypothesized SDMT components: Motor, Memory and Information Processing (Table 2.1). Dispersion was quantified as the bivariate contour ellipse area (BCEA; Steinman, 1965; Crossland & Rubin, 2002):

BCEA = 2πk·σₓ·σᵧ·√(1 − ρ²), with k = −ln(1 − P) and P = 0.68.

Spatial measures are reported in screen pixels; at 65 cm, 1 px ≈ 0.023°. For individual-fixation BCEA, fixations were excluded if they had ≤ 2 samples, contained an interpolated stretch longer than 5 samples, or had ≥ 15% interpolated samples (cf. Wass, Smith & Johnson, 2013).

**Table 2.1. Gaze and behavioral features by hypothesized component**

| Component | Feature | Definition | Unit |
|---|---|---|---|
| Motor | Fixation BCEA | BCEA of the samples within each fixation | px² |
| Motor | PSO BCEA | BCEA of the samples within each PSO | px² |
| Motor | PSO duration | duration of each PSO | ms |
| Motor | Fixation duration | duration of each run of fixation samples | ms |
| Motor | Saccade duration | duration of each run of saccade samples | ms |
| Motor | Saccade latency | external fixation task, Section 2.6 | ms |
| Memory | Searches per trial | number of searches assigned to the trial | count |
| Memory | Revisits per trial | legend items visited in the trial minus unique values visited | count |
| Memory | First-5/last-5 slope | per panel, OLS slope of symbols-per-trial on trial index, using the first 5 and last 5 trials (panels with ≥ 10 trials) | symbols/trial |
| Memory | Typicality slope | change in typicality (Section 2.5.3) between the first and last 10-trial windows of a panel, divided by the difference in mean trial index | 1/trial |
| Memory | Key-entry strategy (memory, proximity, undershoot, overshoot, away) | % of trials in each category of where gaze first entered the legend, relative to the target symbol's legend position and the current position in the grid | % |
| Memory | CCMT, CFMT | external tests, Section 2.6 | [____] |
| Information Processing | Target time | time from the first to the last fixation on the trial's target | ms |
| Motor + Memory | Search distance | summed distance between consecutive fixations within the trial's searches | px |
| Memory + Information Processing | Symbols per trial | number of legend items in the trial's cleaned search sequences | count |
| Memory + Information Processing | Typicality | Section 2.5.3 | symbols |
| Memory + Information Processing | Symbol-trajectory correlation | per panel, Pearson r between the participant's symbols-per-trial sequence and the group mean sequence over trial index (reference participants within ±2 SD of the panel's mean score; ≥ 5 trials) | r |
| Information Processing + Motor | Target-fixation BCEA | BCEA of all samples of the trial's relevant fixations | px² |
| Information Processing + Motor | King-Devick total time | external test, Section 2.6 | [____] |
| Motor + Memory + Information Processing | Fixations per trial | number of fixations in the trial's searches | count |
| Motor + Memory + Information Processing | Search time | summed duration of the trial's searches | ms |
| Other | Markov PC1–PC3 | Section 2.5.2 | a.u. |

**Key-entry categories.** The legend and the test grid were each divided into left, middle and right thirds. A trial's category was determined from three positions: the third of the legend where gaze first entered (E), the third containing the target symbol's legend entry (T), and the third of the grid containing the target (D). The categories were:

- **memory**: E = T;
- **proximity**: E = D;
- **undershoot**: T and D at opposite sides;
- **overshoot**: T in the middle;
- **away**: D in the middle.

Percentages were computed over all trials, including trials without a search and trials in which T = D. The SD across panels was also retained.

## 2.5 Scanpath modeling

### 2.5.1 Transition matrices

Legend visits were modeled as a first-order Markov chain. The states were the nine legend values (1–9) plus two boundary states, ENTER and EXIT, marking the start and end of each search. Within each trial, transitions were counted from the cleaned search sequences:

- ENTER → first value;
- value → value;
- last value → EXIT;
- EXIT → ENTER between consecutive searches of the same trial;
- EXIT → EXIT after the final search;
- ENTER → EXIT for trials without a search.

Consecutive repetitions of the same value were removed, so self-transitions between values were not modeled. Transitions that are structurally impossible (value → ENTER, EXIT → value, value self-transitions) were treated as undefined.

For each panel, two matrices were estimated from the counts by maximum likelihood, without smoothing or pseudocounts:

- a **conditional** matrix, P(B | A) = n(A→B)/n(A→·); rows for unvisited states were set to 0;
- a **joint** matrix, n(A→B)/N, where N is the total number of transitions in the panel. The joint matrix retains how often each state was visited.

Panel matrices were checked for degeneracy (fewer than two defined cells, zero variance, or only 0/1 values; no panel failed). A participant's mean matrix was the unweighted element-wise mean over their valid panels, and at least four panels were required. Analyses were run with and without the ENTER/EXIT states.

As a descriptive measure of directionality, transition asymmetry was computed per panel from the value-to-value transition proportions J as ½·Σ|J − Jᵀ| (0 = fully reciprocal, 1 = fully one-directional), and averaged over panels.

### 2.5.2 Principal component analysis of transition matrices

For each matrix variant, participants' mean matrices were flattened into vectors. Undefined and constant cells (variance ≤ 10⁻⁹) were removed, and each remaining cell was z-scored across participants. Principal component analysis (PCA) was then applied, retaining up to 20 components.

Individual panel matrices were projected into the participant-level PC space to visualize within-participant variability. The contribution of each component to each participant's profile was quantified with squared cosines (Abdi & Williams, 2010).

Scores on the first three components of the joint-probability matrices that include ENTER/EXIT were carried forward as participant features (Markov PC1–PC3).

### 2.5.3 Typicality

Typicality quantified how much a participant's legend-search behavior at a given point in a panel deviated from that of the sample. For each panel and trial index, the reference value was the mean number of legend items visited (symbols per trial) across all eligible participants. Both groups were pooled, and the participant themself was included. Trial typicality was the participant's value minus this reference.

Participants were eligible only if their total number of trials across panels exceeded the 20th percentile of the sample. This kept late trial positions from being represented by too few participants. The participant-level measure was the mean (and SD) of trial typicality.

For typicality slope, the late window of each panel ended at the highest trial index reached by at least 80% of that panel's participants. [____: rationale for the percentile and window choices; consider whether an HC-only or leave-one-out reference is preferable.]

## 2.6 Additional tasks

**Saccade latency.** Saccade latency was measured in a separate fixation/saccade task [____: describe the task: target positions, amplitude, number of trials, timing]. Recording parameters were the same as for the SDMT.

- **Signal.** Dominant-eye gaze from the task block was cleaned as in Section 2.3 (8-SD spike removal, linear interpolation). Recordings with ≥ 20% missing samples were excluded. Events were classified with gazeNET at 600 Hz with the same fixation-merging rule.
- **Latency.** For each trial, latency was the time from target onset to the first sample labeled saccade. Latencies outside 100–500 ms were discarded.
- **Aggregation.** A participant's latency was the mean (and SD) over the retained trials. Valid data were available for 111 of the 134 participants.

**Cognitive tests.** King-Devick total time (KD), [____: full name of CCMT] accuracy (CCMT) and [____: full name of CFMT, e.g., Cambridge Face Memory Test] accuracy (CFMT) were administered by [____] and scored as [____: scoring procedures]. Scores were taken from the study's behavioral summary table. Missing values (HC/pwMS) were: KD 18/3, CCMT 25/10, CFMT 18/3.

**Merging.** All external variables were merged onto the participant feature table by participant ID with a left join, so participants missing external data were retained and those values were left missing.

## 2.7 Statistical analysis

**Reliability.** The internal consistency of each feature was estimated with a random split-half procedure. For participants with at least a minimum number of observations, the observations were randomly divided into two halves, the two half-means were correlated across participants (Pearson r), and the procedure was repeated 1000 times. The mean r is reported. Minimum observations were:

- trial-level features: 150 trials (75 per half);
- panel-level features: 4 panels;
- event-level measures (fixation BCEA, PSO, fixation and saccade durations, saccade latency): 60 events.

[____: decide whether to apply the Spearman–Brown correction.]

**Group comparisons.** pwMS and HC were compared on each participant-level measure with Welch's t-test (two-sided). Only features with at least five participants per group were tested. The false discovery rate across all tested measures was controlled with the Benjamini–Hochberg procedure (q = .05; Benjamini & Hochberg, 1995). [____: effect sizes, e.g., Hedges' g with 95% CI; assumption checks and a non-parametric alternative if required.]

**Associations.** Associations among features, the SDMT score, and the external tests were assessed with Pearson correlations, using pairwise deletion of missing values. These were computed for the whole sample and separately for each group. To aid interpretation, correlation matrices were ordered by hypothesized component and by hierarchical clustering (average linkage on 1 − r with optimal leaf ordering; Bar-Joseph, Gifford & Jaakkola, 2001). The correlation analyses were exploratory, and p values were not corrected for multiple comparisons [____: confirm, or specify a correction].

**Scanpath consistency.** To test whether transition structure is participant-specific, each pair of panel matrices was correlated (Pearson r over defined cells). Within-participant correlations were compared with correlations between panels of different participants and different panel versions using a one-sided Mann–Whitney U test.

In addition, a permutation test was run. Participant labels were shuffled independently within each panel version 1000 times, and the observed mean within-participant correlation was compared with the null distribution, with p = (b + 1)/(m + 1) (Phipson & Smyth, 2010). Group differences on transition-matrix PCs were explored with Mann–Whitney U tests.

**Stability of the symbol-count trajectory.** For each panel, the mean symbols-per-trial curve across trial index was computed, truncated at the mean + 2 SD of the panel score. The similarity of the pwMS and HC curves (Pearson r) was compared with the distribution of r between 1000 random splits of the whole sample into two halves (one-sided permutation p; Phipson & Smyth, 2010).

**Multivariate structure.** PCA was applied to the z-scored participant feature table, with missing values replaced by the column median, and the first three components were retained. Participants on the convex hull of the component space were identified as extreme profiles [____: describe the intended interpretation, e.g., archetype/Pareto-front analysis].

**Software.** Analyses were run in Python 3.11.9 with NumPy 2.2.5, pandas 2.3.1, SciPy 1.16.0, statsmodels 0.14.6, scikit-learn 1.5.2, PyTorch 2.6.0 (gazeNET inference), OpenCV 4.10.0, Matplotlib 3.10.0 and seaborn 0.13.2.

## References (cited above; verify details)

- Abdi, H., & Williams, L. J. (2010). Principal component analysis. *WIREs Computational Statistics, 2*(4), 433–459.
- Bar-Joseph, Z., Gifford, D. K., & Jaakkola, T. S. (2001). Fast optimal leaf ordering for hierarchical clustering. *Bioinformatics, 17*(Suppl. 1), S22–S29.
- Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate. *Journal of the Royal Statistical Society B, 57*(1), 289–300.
- Crossland, M. D., & Rubin, G. S. (2002). The use of an infrared eyetracker to measure fixation stability. *Optometry and Vision Science, 79*(11), 735–739.
- Komogortsev, O. V., et al. (2010). Standardization of automated analyses of oculomotor fixation and saccadic behaviors. *IEEE Transactions on Biomedical Engineering, 57*(11), 2635–2645.
- Kurtzke, J. F. (1983). Rating neurologic impairment in multiple sclerosis: an expanded disability status scale (EDSS). *Neurology, 33*(11), 1444–1452.
- Olsen, A. (2012). *The Tobii I-VT fixation filter.* Tobii Technology.
- Phipson, B., & Smyth, G. K. (2010). Permutation p-values should never be zero. *Statistical Applications in Genetics and Molecular Biology, 9*(1), Article 39.
- Smith, A. (1982). *Symbol Digit Modalities Test: Manual.* Western Psychological Services.
- Steinman, R. M. (1965). Effect of target size, luminance, and color on monocular fixation. *Journal of the Optical Society of America, 55*(9), 1158–1165.
- Wass, S. V., Smith, T. J., & Johnson, M. H. (2013). Parsing eye-tracking data of variable quality. *Behavior Research Methods, 45*(1), 229–250.
- Zemblys, R., Niehorster, D. C., Komogortsev, O., & Holmqvist, K. (2018). Using machine learning to detect events in eye-tracking data. *Behavior Research Methods, 50*(1), 160–181.
- Zemblys, R., Niehorster, D. C., & Holmqvist, K. (2019). gazeNet: End-to-end eye-movement event detection with deep neural networks. *Behavior Research Methods, 51*(2), 840–864.
