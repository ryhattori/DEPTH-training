"""Allen Brain Atlas API: coronal section images with their alignments to CCFv3.

Data: Allen Mouse Brain Atlas (ISH, product 1) and Allen Mouse Brain Connectivity Atlas (product 5),
(c) Allen Institute for Brain Science, api.brain-map.org; research use under the Allen Institute's terms of use.
"""
from __future__ import annotations

import time

import numpy as np
import requests

from . import geometry as G

API = "https://api.brain-map.org/api/v2/data/query.json"
DOWNLOAD = "https://api.brain-map.org/api/v2/section_image_download/{id}"
PRODUCTS = {"ish": 1, "conn": 5}

_session = requests.Session()


def rma(criteria: str, retries: int = 5) -> list:
    """All rows of an RMA query (paged)."""
    rows, start = [], 0
    while True:
        q = f"{criteria},rma::options[num_rows$eq2000][start_row$eq{start}][order$eq'id']"
        for k in range(retries):
            try:
                r = _session.get(API, params={"criteria": q}, timeout=120)
                r.raise_for_status()
                d = r.json()
                if not d.get("success"):
                    raise RuntimeError(str(d.get("msg"))[:500])
                break
            except Exception:                                   # noqa: BLE001
                if k == retries - 1:
                    raise
                time.sleep(5 * (k + 1))
        rows += d["msg"]
        start += d["num_rows"]
        if start >= d["total_rows"] or d["num_rows"] == 0:
            return rows


def coronal_datasets(product: str) -> list:
    """Non-failed coronal SectionDataSets of a product, with their 3-D alignment and specimen id."""
    crit = ("model::SectionDataSet,rma::criteria,[failed$eqfalse],"
            f"products[id$eq{PRODUCTS[product]}],plane_of_section[name$eqcoronal],"
            "rma::include,alignment3d")
    out = []
    for d in rma(crit):
        a = d.get("alignment3d")
        if not a or d.get("reference_space_id") != 9:
            continue
        out.append({"data_set_id": d["id"], "specimen_id": d["specimen_id"], "product": product,
                    "section_thickness": d["section_thickness"],
                    "tvr": [a[f"tvr_{i:02d}"] for i in range(12)]})
    return out


def section_images(data_set_id: int) -> list:
    """The section images of a data set with their 2-D alignment."""
    crit = f"model::SectionImage,rma::criteria,[data_set_id$eq{data_set_id}],rma::include,alignment2d"
    out = []
    for s in rma(crit):
        a = s.get("alignment2d")
        if not a or s.get("failed"):
            continue
        out.append({"section_image_id": s["id"], "section_number": s["section_number"],
                    "width_full": s["image_width"], "height_full": s["image_height"],
                    "resolution_um": s["resolution"],
                    "tsv": [a[f"tsv_{i:02d}"] for i in range(6)]})
    return out


def download_image(section_image_id: int, downsample: int, retries: int = 5) -> bytes:
    """JPEG bytes of a section image downsampled by 2**downsample."""
    for k in range(retries):
        try:
            r = _session.get(DOWNLOAD.format(id=section_image_id),
                             params={"downsample": downsample, "quality": 90}, timeout=300)
            r.raise_for_status()
            if not r.content[:3] == b"\xff\xd8\xff":
                raise RuntimeError(f"not a JPEG: {r.content[:80]!r}")
            return r.content
        except Exception:                                       # noqa: BLE001
            if k == retries - 1:
                raise
            time.sleep(5 * (k + 1))
    raise RuntimeError("unreachable")


def anchoring_for(ds: dict, im: dict, width: int, height: int) -> np.ndarray:
    """QuickNII anchoring of a downloaded image of width x height pixels (downsampled from full resolution:
    the scale is taken from the image sizes, so it holds whatever rounding the server applied)."""
    scale = np.array([im["width_full"] / width, im["height_full"] / height])
    f =G.allen_pixel_to_ccf(im["tsv"], ds["tvr"], im["section_number"], ds["section_thickness"], scale)
    return G.anchoring_from_affine(f, width, height)
