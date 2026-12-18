# Approximate Gamma-ray energies (keV). 
# Taken from ENSDF, either the level energies or difference of energy levels
# Not exact gamma-ray energies, as nuclear recoil was forgotten to be accounted for. Should matter very little for evaluation

from data_reader import MEASURED_DIR
ANIHILATION_PEAK_ENERGY_KEV = [
    511
] 


SI28_PEAK_ENERGIES_KEV = [
    1779.0,   # 2+ 1779 -> 0+ ground state
    2838.3,   # 4+ 4618 -> 2+ 1779
    3200.7,   # 0+ 4980 -> 2+ 1779
    4497.4,   # 6276 -> 1779
    5099.7,   # 3- 6879 -> 1779
    5600.6,   # 2+ 7381 -> 1779
    6878.8,   # 3- 6879 -> 0+
    7380.6,   # 2+ 7381 -> 0+
]

# 27Al peaks (a contaminant in the 28Si run)
AL27_PEAK_ENERGIES_KEV = [
    843.8,    # 1/2+ 844 -> 5/2+ ground state
    1014.4,   # 3/2+ 1014 -> 5/2+ ground state
    2211.0,   # 7/2+ 2211 -> 5/2+ ground state
]

# Further 27Al transitions, used when 27Al is the target
AL27_TARGET_EXTRA_PEAK_ENERGIES_KEV = [
    1720.3,   # 2735 -> 1014
    2734.9,   # 5/2+ 2735 -> ground state
    3004.2,   # 9/2+ 3004 -> ground state
]

# Reaction products seen in the 27Al run
MG24_PEAK_ENERGIES_KEV = [1368.7]   # 2+ 1369 -> 0+ in 24Mg
MG26_PEAK_ENERGIES_KEV = [1808.7]   # 2+ 1809 -> 0+ in 26Mg

PD106_PEAK_ENERGIES_KEV = [
    511.9,    # 2+ 512 -> 0+ (overlaps the 511 keV annihilation peak)
    616.2,    # 2+ 1128 -> 2+ 512
    621.9,    # 0+ 1134 -> 2+ 512
    717.4,    # 4+ 1229 -> 2+ 512
    1050.4,   # 2+ 1562 -> 2+ 512
    1128.0,   # 2+ 1128 -> 0+
]

# Contaminants: oxygen in the target or its oxide layer, carbon build-up on the target
O16_PEAK_ENERGIES_KEV = [
    6129.9,   # 3- 6130 -> 0+ ground state
    6917.1,   # 2+ 6917 -> 0+ ground state
    7115.2,   # 1- 7117 -> 0+ ground state
]
C12_PEAK_ENERGIES_KEV = [
    4438.9,   # 2+ 4439 -> 0+ ground state (often Doppler-broadened in-beam)
]
CONTAMINANT_PEAK_ENERGIES_KEV = O16_PEAK_ENERGIES_KEV + C12_PEAK_ENERGIES_KEV

# Per target: plot label, default peaks, where the measured spectrum ends, zoom range of panel 2
TARGETS = {
    "Si28": {
        "label": r"$^{28}$Si",
        "peaks": SI28_PEAK_ENERGIES_KEV + AL27_PEAK_ENERGIES_KEV + CONTAMINANT_PEAK_ENERGIES_KEV,
        "keVUpperCutoff": 11300.0,
        "keVZoom": (300.0, 3500.0),
        "histogramName": "energy_cal_labr",
        "rootPath" : MEASURED_DIR /  "si28-sirius-20190313-142346.root",

    },
    "Al27": {
        "label": r"$^{27}$Al",
        "peaks": (AL27_PEAK_ENERGIES_KEV + AL27_TARGET_EXTRA_PEAK_ENERGIES_KEV + MG24_PEAK_ENERGIES_KEV
                  + MG26_PEAK_ENERGIES_KEV + CONTAMINANT_PEAK_ENERGIES_KEV),
        "keVUpperCutoff": 9900.0,
        "keVZoom": (300.0, 3500.0),
        "histogramName": "h_LaBr3_energy",
        "rootPath" : MEASURED_DIR /  "27Al_cal2.root",
                
    },
    "Pd106": {
        "label": r"$^{106}$Pd",
        "peaks": PD106_PEAK_ENERGIES_KEV + CONTAMINANT_PEAK_ENERGIES_KEV,
        "keVUpperCutoff": 5200.0,  # the 106Pd spectrum has hardly any counts above about 5 MeV
        "keVZoom": (300.0, 2000.0),
        "histogramName": "h_LaBr3_energy",
        "rootPath" : MEASURED_DIR /  "106Pd_27th.root",
                
    },
}