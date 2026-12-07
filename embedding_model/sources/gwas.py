"""The GWAS Catalog: the traits that studies report, mapped to ontology terms.

The GWAS Catalog's curators map each study's reported trait, as its authors
wrote it, to one or more terms of EFO or of an ontology that EFO imports, for
example MONDO. The release file ``gwas-efo-trait-mappings.tsv`` holds one row
per trait and term. The manifest pins a release by its date, for example
``2026-11-19``, and the fetch reads it from the Catalog's release archive.
"""

import csv

import pandas as pd

from embedding_model.download import downloaded
from embedding_model.manifests import file_sha256, pinned

RELEASE = "GWAS Catalog trait mappings"
# The archive keeps each release in a folder named by its date, as
# 2026/11/19.
ARCHIVE = (
    "https://ftp.ebi.ac.uk/pub/databases/gwas/releases/{folder}/"
    "gwas-efo-trait-mappings.tsv"
)
COLUMNS = {
    "Disease trait": "trait",
    "EFO term": "term_label",
    "EFO URI": "term_iri",
    "Parent term": "parent_label",
    "Parent URI": "parent_iri",
}
# The terms of use, as an SPDX license expression. The terms are in
# embedding_model/docs/licenses.md, which CITATION points to.
LICENSE = "LicenseRef-EMBL-EBI-Terms-of-Use"
CITATION = "embedding_model/docs/licenses.md#gwas-catalog"


def read_mappings(path):
    """The release's trait mappings, one row per reported trait and term.

    Each row also has the term's short id, the last part of its IRI, for
    example ``MONDO_0004979``. The Catalog states no restriction on any row,
    so every row is open. The file quotes no field, so a quote mark is text,
    as in a trait that starts with one.

    Args:
        path (Path): ``gwas-efo-trait-mappings.tsv``.

    Returns:
        pd.DataFrame: COLUMNS' names, ``term_id`` and ``open``, sorted by
            trait and ``term_id``.

    Raises:
        ValueError: If the file lacks one of COLUMNS.
    """
    release = pd.read_csv(
        path, sep="\t", dtype=str, keep_default_na=False, quoting=csv.QUOTE_NONE
    )
    missing_columns = [column for column in COLUMNS if column not in release.columns]
    if missing_columns:
        raise ValueError(f"{path.name} has no column {', '.join(missing_columns)}")
    mappings = release[list(COLUMNS)].rename(columns=COLUMNS)
    mappings.insert(
        2, "term_id", mappings.term_iri.str.rstrip("/").str.rsplit("/", n=1).str[-1]
    )
    mappings["open"] = True
    return mappings.sort_values(["trait", "term_id"], ignore_index=True)


def fetch_source(downloads, manifest):
    """Fetch the trait mappings of the release that the manifest pins.

    Args:
        downloads (Path): Where downloaded files are kept between fetches.
        manifest (dict): The committed manifest. Its release entry gives the
            release's date.

    Returns:
        tuple[dict[str, pd.DataFrame], list[dict], dict]: Three values:

            - the table ``mappings``, from read_mappings
            - the manifest's sources
            - the counts that the fetch prints
    """
    version = pinned(manifest, RELEASE)["version"]
    url = ARCHIVE.format(folder=version.replace("-", "/"))
    path = downloaded(url, downloads / f"gwas-efo-trait-mappings-{version}.tsv")
    mappings = read_mappings(path)
    counts = {
        "mappings": len(mappings),
        "traits": int(mappings.trait.nunique()),
        "terms": int(mappings.term_id.nunique()),
    }
    print(
        f"  {counts['mappings']:,} mappings of {counts['traits']:,} traits"
        f" to {counts['terms']:,} terms"
    )
    sources = [
        {
            "role": "release",
            "name": RELEASE,
            "location": url,
            "version": version,
            "sha256": file_sha256(path),
            "license": LICENSE,
            "citation": CITATION,
        }
    ]
    return {"mappings": mappings}, sources, counts
