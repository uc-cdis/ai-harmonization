"""dbGaP's public data dictionaries, as a source of training pairs.

The fetch reads one release of each study from dbGaP's study folders, through
``embedding_model.dbgap``. The committed manifest pins each release, one entry
for each. Without pins, the fetch reads each study's latest release, and
``--update-manifest`` then pins them. dbGaP keeps every published release, so
a later fetch reads the same files.

``parse_dbgap_table`` reads each phenotype table: each variable's name,
description, type and coded values. The type is the one that
``resolve_variable_type`` gives, in ``ai_harmonization.dbgap``'s words:
dbGaP's calculated type, from the table's variable report, where it says more
than ``string``.

A fetch sends a request for each page that it has not kept, at most 3 a
second, as NCBI's guidelines for scripts ask. A first fetch can take up to 4
hours.
"""

from xml.etree.ElementTree import ParseError

import pandas as pd

from embedding_model.dbgap import (
    STUDIES,
    release_tables,
    release_url,
    releases,
    studies,
    table_files,
    table_variables,
)
from embedding_model.sources.common import not_found, stop_error

# The role of a release's entry in the manifest, which pins the release.
RELEASE = "release"
VARIABLE_COLUMNS = ["study", "table", "variable", "name", "description", "type"]
VALUE_COLUMNS = ["study", "table", "variable", "position", "label"]
# dbGaP releases the dictionaries at its open-access level, and they state no
# license of their own. The terms, as an SPDX license expression, are in
# embedding_model/docs/licenses.md, which CITATION points to.
LICENSE = "LicenseRef-dbGaP-Open-Access"
CITATION = "embedding_model/docs/licenses.md#dbgap"


def read_table(dictionary, report, study):
    """The variables of one phenotype table, and each one's coded values.

    Args:
        dictionary (Path): The table's data dictionary.
        report (Path | None): The table's variable report, which gives the
            calculated types, or None.
        study (str): The study's accession, for example ``phs999999``.

    Returns:
        tuple[list[dict], list[dict]]: The variables, in VARIABLE_COLUMNS,
            and their coded values' labels, in VALUE_COLUMNS, in the
            dictionary's order. A table or a variable is its accession
            without its version, for example ``phv99999901``.

    Raises:
        xml.etree.ElementTree.ParseError: If the dictionary is not
            well-formed XML.
    """
    table_id, parsed_variables = table_variables(dictionary, report)
    row_key = {"study": study, "table": table_id.split(".")[0]}
    variables, values = [], []
    for parsed_variable in parsed_variables:
        variable = parsed_variable["accession"].split(".")[0]
        variables.append(
            {
                **row_key,
                "variable": variable,
                "name": parsed_variable["name"],
                "description": parsed_variable["description"],
                "type": parsed_variable["type"],
            }
        )
        values += [
            {**row_key, "variable": variable, "position": position, "label": label}
            for position, label in enumerate(parsed_variable["values"])
        ]
    return variables, values


def latest_releases(downloads):
    """Each study's latest release, from dbGaP's study list and each study's page.

    It gives the last of each study's releases, as ``releases`` sorts them,
    and keeps the list and the study pages in ``studies/`` for the next fetch.

    It leaves out a study without a release, and a study whose page is not
    found.

    Args:
        downloads (Path): Where the pages are kept between fetches, in
            ``studies/``.

    Returns:
        list[str]: The release folders, for example ``phs999999.v2.p1``.

    Raises:
        ValueError: If the study list is an unexpected page.
        requests.RequestException: If the study list cannot be downloaded.
        RuntimeError: If a study's page cannot be downloaded, other than a
            page not found, or is an unexpected page.
    """
    study_pages = downloads / "studies"
    study_accessions = studies(study_pages)
    release_folders = []
    for index, study in enumerate(study_accessions, start=1):
        if index % 250 == 0:
            print(f"  {index:,} of {len(study_accessions):,} studies")
        try:
            study_releases = releases(study, study_pages)
        except Exception as error:
            if not_found(error):
                continue
            raise stop_error(f"a page under {STUDIES}{study}/", error) from error
        if study_releases:
            release_folders.append(study_releases[-1])
    return release_folders


def read_release(release_folder, downloads):
    """A release's phenotype tables, downloaded once and read.

    It gives the variables and the coded values of each table that has a data
    dictionary, and how many such tables the release has.

    It leaves out a table whose dictionary is not well-formed XML, as dbGaP
    serves a few, and names that dictionary. It gives nothing for a release
    without phenotype tables: such a release has no
    ``pheno_variable_summaries/`` folder, so its page is not found.

    Args:
        release_folder (str): The release's folder, for example
            ``phs999999.v2.p1``.
        downloads (Path): Where downloaded pages are kept between fetches.

    Returns:
        tuple[list[dict], list[dict], int, list[str]] | None: The variables,
            the values, the number of tables, and the names of the
            dictionaries that could not be read; or None for a release
            without a table.

    Raises:
        RuntimeError: If the release's page or a table's file cannot be
            downloaded, other than the release's page not found, or is an
            unexpected page or file.
    """
    url = release_url(release_folder)
    try:
        release_files = release_tables(release_folder, downloads)
    except Exception as error:
        if not_found(error):
            return None
        raise stop_error(f"a page under {url}", error) from error
    try:
        table_file_paths = [
            table_files(release_folder, file_names, downloads)
            for _, file_names in sorted(release_files.items())
            if "data_dict" in file_names
        ]
    except Exception as error:
        raise stop_error(f"a page under {url}", error) from error
    if not table_file_paths:
        return None
    variables, values, unread_dictionaries = [], [], []
    for dictionary, report in table_file_paths:
        try:
            table_variable_rows, table_value_rows = read_table(
                dictionary, report, release_folder.split(".")[0]
            )
        except ParseError:
            unread_dictionaries.append(dictionary.name)
            continue
        variables += table_variable_rows
        values += table_value_rows
    return variables, values, len(table_file_paths), unread_dictionaries


def fetch_source(downloads, manifest):
    """Fetch each table of each release that the manifest pins, or else of each study's latest release.

    It reads each table's variables and their coded values, from its data
    dictionary and, if the release has one, its variable report.

    It leaves out a release without phenotype tables: such a release has no
    ``pheno_variable_summaries/`` folder, so its page is not found. It also
    leaves out a table whose dictionary is not well-formed XML, as dbGaP
    serves a few, and counts it.

    Args:
        downloads (Path): Where downloaded pages are kept between fetches.
        manifest (dict): The committed manifest. Its entries of role RELEASE
            pin the releases.

    Returns:
        tuple[dict[str, pd.DataFrame], list[dict], dict]: Three values:

            - the tables ``variables`` and ``values``, which share the key
              ``study``, ``table`` and ``variable``
            - the manifest's sources: one entry for each release that has a
              table
            - the counts that the fetch prints

    Raises:
        ValueError: As in ``latest_releases``.
        requests.RequestException: As in ``latest_releases``.
        RuntimeError: If a release's page or a table's file cannot be
            downloaded, other than a release page not found, or is an
            unexpected page or file. The kept pages are not downloaded again,
            so a new fetch tries only the rest. Also if a pinned release gives
            no table, so that its pin is not lost: its entry in the manifest
            must change.
    """
    pinned_releases = [
        source["version"]
        for source in manifest.get("sources", [])
        if source["role"] == RELEASE
    ]
    release_folders = pinned_releases or latest_releases(downloads)
    variables, values, read_releases, table_count = [], [], [], 0
    unread_dictionaries = []
    for index, release_folder in enumerate(release_folders, start=1):
        if index % 250 == 0:
            print(f"  {index:,} of {len(release_folders):,} releases")
        release_contents = read_release(release_folder, downloads)
        if release_contents is None:
            continue
        release_variables, release_values, release_table_count, release_unread = (
            release_contents
        )
        read_releases.append(release_folder)
        table_count += release_table_count
        variables += release_variables
        values += release_values
        unread_dictionaries += release_unread
    lost_pins = sorted(set(pinned_releases) - set(read_releases))
    if lost_pins:
        raise RuntimeError(
            f"pinned releases give no table: {', '.join(lost_pins)}. Fix or"
            " delete their entries in dbgap.json, then make a new version, as"
            " embedding_model/docs/manifests.md#making-a-new-version says"
        )
    tables = {
        "variables": pd.DataFrame(variables, columns=VARIABLE_COLUMNS)
        .drop_duplicates()
        .assign(open=True)
        .sort_values(["study", "table", "variable"], ignore_index=True),
        "values": pd.DataFrame(values, columns=VALUE_COLUMNS)
        .drop_duplicates()
        .sort_values(["study", "table", "variable", "position"], ignore_index=True),
    }
    counts = {
        "releases": len(read_releases),
        "tables": table_count,
        "unread_dictionaries": len(unread_dictionaries),
        "variables": len(tables["variables"]),
    }
    print(
        f"  {counts['releases']:,} releases with phenotype tables:"
        f" {counts['tables']:,} tables, {counts['variables']:,} variables"
    )
    if unread_dictionaries:
        print(
            f"  {len(unread_dictionaries):,} dictionaries are not well-formed XML,"
            f" so their tables are left out: {', '.join(unread_dictionaries)}"
        )
    sources = [
        {
            "role": RELEASE,
            "name": f"dbGaP variable summaries, {release_folder.split('.')[0]}",
            "location": release_url(release_folder),
            "version": release_folder,
            "license": LICENSE,
            "citation": CITATION,
        }
        for release_folder in read_releases
    ]
    return tables, sources, counts
