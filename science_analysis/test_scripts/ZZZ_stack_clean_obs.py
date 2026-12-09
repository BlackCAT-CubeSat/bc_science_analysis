from datetime import datetime
import os
from pathlib import Path
from tqdm import tqdm
import warnings

from astropy.io import fits
from astropy.wcs import FITSFixedWarning, WCS
import numpy as np
from reproject import reproject_exact
from reproject.mosaicking import (
    find_optimal_celestial_wcs,
    reproject_and_coadd,
)

from bc_caldb import CURRENT_CALDB_VER
from science_analysis import extract_paths, BCImageAnalysis


warnings.filterwarnings("ignore", category=FITSFixedWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


# BASE CONSTANTS
IMAGE_ANALYZER = BCImageAnalysis(caldb_version=CURRENT_CALDB_VER, resolution=8)

# EFFICIENCY CONSTANTS
MASK_PATTERN = IMAGE_ANALYZER.imager.instrument.mask_pattern
MASK_OPEN_CELL_FRACTION = np.sum(MASK_PATTERN) / np.prod(MASK_PATTERN.shape)
CODED_MASK_CALDB = IMAGE_ANALYZER.imager.instrument._coded_mask
MASK_OPEN_CELL_AREA = CODED_MASK_CALDB.cdelt1 * CODED_MASK_CALDB.cdelt2
MASK_OPEN_CELL_OPEN_AREA = CODED_MASK_CALDB.maskcelx * CODED_MASK_CALDB.maskcely
MASK_OPEN_CELL_OPENNESS = MASK_OPEN_CELL_OPEN_AREA / MASK_OPEN_CELL_AREA
MASK_OPENNESS = MASK_OPEN_CELL_FRACTION * MASK_OPEN_CELL_OPENNESS

BADPIX_CALDB = IMAGE_ANALYZER._badpix
GOODPIX0 = (1 - BADPIX_CALDB.badpix_0)
GOODPIX1 = (1 - BADPIX_CALDB.badpix_1)
GOODPIX2 = (1 - BADPIX_CALDB.badpix_2)
GOODPIX3 = (1 - BADPIX_CALDB.badpix_3)
GOODPIX_FRACTION = np.sum(
    [
        np.sum(GOODPIX0),
        np.sum(GOODPIX1),
        np.sum(GOODPIX2),
        np.sum(GOODPIX3),
    ]
) / (4 * 550 * 550)

EFFICIENCY = EFFICIENCY = MASK_OPENNESS * GOODPIX_FRACTION

# PATH CONSTANTS
L1_PATH = Path("/archive/science_operations/level1")

Q_I_DIR_PATH = L1_PATH.parent / "flux_q_is"
R_I_DIR_PATH = L1_PATH.parent / "flux_r_is"
Q_I_DIR_PATH.mkdir(parents=True, exist_ok=True)
R_I_DIR_PATH.mkdir(parents=True, exist_ok=True)


MEMMAP_PATH = L1_PATH.parent / "flux_memmaps"
MEMMAP_PATH.mkdir(parents=True, exist_ok=True)
CO_Q_I_PATH = MEMMAP_PATH / "co_q_i_hdus.dat"
CO_R_I_PATH = MEMMAP_PATH / "co_r_i_hdus.dat"
FOOTPRINT_PATH = MEMMAP_PATH / "footprint.dat"
FLUX_PATH = MEMMAP_PATH / "flux.dat"
FLUX_UNCERT_PATH = MEMMAP_PATH / "flux_uncert.dat"

FLUX_FITS_PATH = L1_PATH.parent / "flux.fits"
FLUX_UNCERT_FITS_PATH = L1_PATH.parent / "flux_uncert.fits"

TEMP_PATH = Path("/archive/science_operations/flux_temp")
TEMP_PATH.mkdir(parents=True, exist_ok=True)
os.environ["TMPDIR"] = str(TEMP_PATH)
OBSIDS = [
    "202611271303",
    "202611271357",
    "202611271438",
    "202611271443",
    "202611271615",
    "202611271619",
    # "202611271712",
    # "202611271749",
    # "202611271754",
    # "202611271926",
    # "202611272039",
    # "202611272103",
    # "202611272240",
    # # "202611280330",   # Very Short Live Time
    # "202611280415",
    # "202611280505",
    # "202611280510",
    # "202611280553",
    # "202611280633",
    # "202611280637",
    # "202611280642",
    # "202611280906",
    # "202611280916",
    # "202611280954",
    # "202611281223",
    # "202611281314",
    # "202611281319",
    # "202611281359",
    # "202611281451",
    # "202611281456",
    # "202611281626",
    # "202611281631",
    # "202611281633",
    # "202611281805",
    # "202611281810",
    # "202611281937",
    # "202611281942",
    # "202611282114",
    # "202611282119",
    # "202611282251",
    # "202611282256",
    # "202611282301",
    # "202611290037",
    # # "202611290204",   # One+ Det. Missing Events in Live Time Window
    # "202611290209",
    # "202611290513",
    # "202611290518",
    # "202611290650",
    # "202611290659",
    # "202611290835",
    # "202611291010",
    # "202611301515",
    # "202611301655",
    # "202611301658",
    # "202611301748",
    # "202611301827",
    # "202611301831",
    # "202611302004",
    # "202611302054",
    # "202611302139",
    # "202611302143",
    # "202611302316",
    # "202611302320",
    # "202612010321",
    # "202612010410",
    # "202612010538",
    # "202612010542",
    # "202612010715",
    # "202612010807",
    # "202612010816",
    # "202612010850",
    # "202612010854",
    # "202612010943",
    # "202612010953",
    # "202612011036",
    # # "202612011129",   # One+ Det. Missing Events in Live Time Window
    # # "202612011446",   # One+ Det. Missing Events in Live Time Window
    # "202612011530",
    # "202612011623",
    # "202612011705",
    # "202612011709",
    # "202612011712",
    # "202612011759",
    # "202612011840",
    # "202612011843",
    # "202612011938",
    # "202612012017",
    # "202612012021",
    # "202612012112",
    # "202612012116",
    # "202612012154",
    # "202612012250",
    # "202612012330",
    # "202612012334",
    # "202612020101",
    # "202612020106",
    # "202612020110",
    # "202612020247",
    # "202612020418",
    # "202612020505",
    # "202612020550",
    # "202612020554",
    # "202612020558",
    # "202612020727",
    # "202612020735",
    # "202612020819",
    # "202612020829",
    # "202612020903",
    # "202612020907",
    # "202612020912",
    # "202612021046",
    # "202612021051",
    # "202612021404",
    # "202612021408",
    # "202612021459",
    # "202612021538",
    # "202612021541",
    # "202612021545",
    # "202612021638",
    # "202612021718",
    # "202612021722",
    # "202612021805",
    # "202612021852",
    # "202612021945",
    # "202612021955",
    # "202612022031",
    # "202612022121",
    # "202612022207",
    # "202612022339",
    # "202612022344",
    # "202612030117",
    # "202612030122",
    # "202612030431",
    # "202612030435",
    # "202612030517",
    # "202612030603",
    # "202612030607",
    # "202612030739",
    # "202612030747",
    # "202612030923",
    # "202612030928",
    # "202612031017",
    # "202612031056",
    # "202612031154",
    # "202612031203",
    # "202612031239",
    # "202612031327",
    # "202612031416",
    # "202612031420",
    # "202612031511",
    # "202612031551",
    # "202612031555",
    # "202612031559",
    # "202612031648",
    # "202612031728",
    # "202612031732",
    # "202612031736",
    # "202612031903",
    # "202612031908",
    # "202612031958",
    # "202612032002",
    # "202612032042",
    # "202612032046",
    # "202612032135",
    # "202612032138",
    # "202612032215",
    # "202612032219",
    # "202612032222",
    # "202612032312",
    # "202612032352",
    # "202612032356",
    # "202612040129",
    # "202612040308",
    # "202612040352",
    # "202612040443",
    # "202612040529",
    # "202612040616",
    # "202612040620",
    # "202612040709",
    # "202612040752",
    # "202612040757",
    # "202612040802",
    # "202612040852",
    # "202612040938",
    # "202612041109",
    # "202612041113",
    # "202612041117",
    # "202612041206",
    # "202612041252",
    # "202612041257",
    # "202612041340",
    # "202612041427",
    # "202612041432",
    # "202612041516",
    # "202612041526",
    # "202612041605",
    # "202612041608",
    # "202612041702",
    # "202612041745",
    # "202612041830",
    # # "202612041855",   # One+ Det. Missing Events in Live Time Window
    # "202612042208",
    # "202612042232",
    # "202612042235",
    # "202612050003",
    # "202612050008",
    # "202612050012",
    # "202612050143",
    # "202612050148",
    # "202612050151",
    # "202612050321",
    # "202612050455",
    # "202612050459",
    # "202612050629",
    # "202612050633",
    # "202612050727",
    # "202612050808",
    # "202612050813",
    # "202612050904",
    # "202612050943",
    # "202612050948",
    # "202612050952",
    # "202612051041",
    # "202612051129",
    # "202612051306",
    # "202612051353",
    # "202612051443",
    # # "202612051536",   # One+ Det. Missing Events in Live Time Window
    # "202612051618",
    # "202612051625",
    # "202612081023",
    # "202612081027",
    # "202612081210",
    # "202612081303",
    # "202612081344",
    # "202612081430",
    # "202612081440",
    # "202612081518",
    # "202612081522",
    # "202612081526",
    # "202612081607",
    # "202612081616",
    # "202612081630",
    # "202612081653",
    # "202612081702",
    # "202612081744",
    # "202612081753",
    # "202612081757",
    # "202612081807",
    # "202612081831",
    # "202612081836",
    # "202612081920",
    # "202612081930",
    # "202612081944",
    # "202612082008",
    # "202612082057",
    # "202612082107",
    # "202612082121",
    # "202612082144",
    # "202612082320",
    # "202612090054",
    # "202612090237",
    # "202612090407",
    # "202612090414",
    # "202612090459",
    # "202612090544",
    # "202612090548",
    # "202612090637",
    # "202612090713",
    # "202612090717",
    # "202612090721",
    # "202612090724",
    # "202612090728",
    # "202612090812",
    # "202612090823",
    # "202612090856",
    # "202612090900",
    # "202612090903",
    # "202612090951",
    # "202612091001",
    # "202612091033",
    # "202612091037",
    # "202612091041",
    # "202612091045",
    # "202612091137",
    # "202612091219",
    # "202612091314",
]


for idx, obsid in enumerate(OBSIDS):
    print(f"Starting flux analysis of observation {obsid} at {datetime.now()}...")
    evt_path, att_path, _ = extract_paths(L1_PATH, obsid)

    evt, head = fits.getdata(evt_path, 1, header=True)

    t_min = head["TSTABLE"]
    t_max = np.inf
    for detid in range(4):
        det_mask = evt["DETID"] == detid
        t_mask = (evt["TIME"] >= t_min)*(evt["TIME"] <= t_max)
        det_evt = evt[det_mask*t_mask]
        t_min = max(t_min, det_evt["TIME"].min())
        t_max = min(t_max, det_evt["TIME"].max())
    t_mask = (evt["TIME"] >= t_min)*(evt["TIME"] <= t_max)
    evt = evt[t_mask]
    livetime = (evt["TIME"].max() - evt["TIME"].min()) * IMAGE_ANALYZER.LIVETIME_FRACTION

    att = fits.getdata(att_path, 1)
    t_mask = (att["TIME"] >= t_min)*(att["TIME"] <= t_max)
    att = att[t_mask]
    IMAGE_ANALYZER.set_ra_dec_roll(*np.median(att["POINTING"], axis=0))

    _, q_i_hdu, r_i_hdu, _ = IMAGE_ANALYZER.eventlist_to_flux_components(
        counts=evt,
        header=head,
        add_wcs=True,
        skip_peakless=False,
    )
    q_i_hdu.writeto(Q_I_DIR_PATH / f"q_i_{idx}.fits", overwrite=True)
    r_i_hdu.writeto(R_I_DIR_PATH / f"r_i_{idx}.fits", overwrite=True)
print()

print(f"Finding optimal WCS at {datetime.now()}...")
hdus = [file_path for file_path in Q_I_DIR_PATH.glob("*.fits")]
optimal_wcs, optimal_shape = find_optimal_celestial_wcs(input_data=hdus, hdu_in=0)
reproject_kwargs = {
    "output_projection": optimal_wcs,
    "shape_out": optimal_shape,
    "reproject_function": reproject_exact,
    "combine_function": "sum",
    "intermediate_memmap": True,
    "progress_bar": tqdm,
    # "parallel": True,
}
print()

print(f"Creating memmapped arrays at {datetime.now()}...")
coadded_q_i = np.memmap(CO_Q_I_PATH, dtype="float64", mode="w+", shape=optimal_shape)
coadded_r_i = np.memmap(CO_R_I_PATH, dtype="float64", mode="w+", shape=optimal_shape)
coadded_footprint = np.memmap(FOOTPRINT_PATH, dtype="float64", mode="w+", shape=optimal_shape)
coadded_flux_map = np.memmap(FLUX_PATH, dtype="float64", mode="w+", shape=optimal_shape)
coadded_flux_uncertainty_map = np.memmap(FLUX_UNCERT_PATH, dtype="float64", mode="w+", shape=optimal_shape)
print()

print(f"Reprojecting and coadding Q_I at {datetime.now()}...")
coadded_q_i, coadded_footprint = reproject_and_coadd(input_data=hdus, hdu_in=0, **reproject_kwargs)
print()

print(f"Reprojecting and coadding R_I at {datetime.now()}...")
hdus = [file_path for file_path in R_I_DIR_PATH.glob("*.fits")]
coadded_r_i, coadded_footprint = reproject_and_coadd(input_data=hdus, hdu_in=0, **reproject_kwargs)
print()

print(f"Calculating flux at {datetime.now()}...")
np.divide(coadded_q_i, coadded_r_i, out=coadded_flux_map)
coadded_flux_map *= (1 / (EFFICIENCY * 10_000))
print()

print(f"Calculating flux uncertainty at {datetime.now()}...")
np.sqrt(1 / coadded_r_i, out=coadded_flux_uncertainty_map)
coadded_flux_map *= (1 / (EFFICIENCY * 10_000))
print()

# coadded_flux_map_hdu = fits.PrimaryHDU(coadded_flux_map, header=optimal_wcs.to_header())
# coadded_flux_uncertainty_map_hdu = fits.PrimaryHDU(coadded_flux_uncertainty_map, header=optimal_wcs.to_header())

# coadded_flux_map_hdu.writeto(FLUX_FITS_PATH, overwrite=True)
# coadded_flux_uncertainty_map_hdu.writeto(FLUX_UNCERT_FITS_PATH, overwrite=True)
