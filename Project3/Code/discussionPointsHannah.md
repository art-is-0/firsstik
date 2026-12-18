# Discussion points (Hannah)

Reminders only, not report text. Numbers are from the notebook checks in December 2026; rerun before quoting.
**(check)** = not verified yet.

## Labels from the Gaussian fits
- Measured data has no truth, only fitted labels; the label list is incomplete
- Testing the labeler on simulated spectra, where the truth is known
- Pulls: shifted mean = bias, width above 1 = errors too small
- Isolated peaks (nearest neighbour > 4 FWHM): pulls close to a standard normal, 99 % within ±3
- Close peaks (< 0.5 FWHM): only 32 % within ±3; one Gaussian in a ±2 FWHM window
- 27Al 1700.0 / 1720.3 keV: fits pulled towards each other in all 27 spectra
- Reduced χ² does not catch these (28Si 5089.6 keV: median 0.95, mean pull 18)
- Large pull is not the same as a large error in keV (27Al 1808.7 keV: pull 2.3, about 1.2 keV)
- Fits stuck at a parameter limit, with zero error and not flagged as failed (28Si 7115.2 keV)
- Simulated fits start from the exact true energies, so they are optimistic

## Quality cuts
- Cut on distance to the nearest peak, known before fitting; not on the pull (circular, impossible on measured data)
- Choice of limit: 2 FWHM keeps 33 % of the fits, 3 FWHM keeps 17 %
- Which neighbours count: weak peaks, contaminants, 511 keV
- Limit chosen before looking at model results
- Remaining labels are the easier peaks, so measured recall only describes well-separated peaks
- Alternative: fitting close peaks together

## The 511 keV peak
- Fitted well in simulated 27Al and 28Si (median offset 0.02 keV)
- 106Pd: 511.0 and 511.9 keV cannot be separated; one merged label?
- Doppler broadening of real annihilation peaks, not in the simulation; `fwhmRatio` in measured data **(check)**
- Models are scored on peak types 0-2, without 511; how was it treated in training? **(check)**

## Simulated vs measured spectra
- Measured peaks often wider and Compton edges more spread out
- Measured peaks 3-10 keV above the reference energies; calibration
- What is fitted per detector (peak areas, background level, threshold) and what is shared (peak positions, FWHM curve, background shape)
- Background shape taken from one 28Si detector
- Total counts: 106Pd about 7e4, just below the training range (1e5-1e7)
- Bin width of measured data (1-2 keV) is inside the training range, so no rebinning
- Not simulated: crosstalk, backscatter, coincidence summing, bremsstrahlung escape, housing and neighbouring detectors

## Comparing the models
- Model vs truth, labeler vs truth and model vs labeler on simulated data; only model vs labeler on measured data
- Detections without a label are "unlabelled detections", not false positives; precision is a lower bound
- Recall per peak energy, e.g. 843.8 keV near a Compton edge vs 1014.4 keV
- Position error in keV, compared with the labeler's own error
- Spread over detectors as the uncertainty; same nuclei and peaks, so not fully independent tests
- `find_peaks` as a baseline and sanity check
- Size of the drop from simulated to measured data, and its likely causes
- Why precision, recall and F0.5 rather than accuracy

## Sources to find or verify
- Pulls: Demortier & Lyons, "Everything you always wanted to know about pulls" (CDF note) **(check)**
- Klein-Nishina: the 1929 paper, NBS Circular 542 (Nelms), Leo ch. 2 **(check)**
