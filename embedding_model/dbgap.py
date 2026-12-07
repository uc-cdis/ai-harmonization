"""dbGaP's public study folders: each release's data dictionaries and variable reports.

dbGaP's FTP site, STUDIES, has a folder for each study, for example
``phs999999/``, with a folder for each of its releases, for example
``phs999999.v1.p1/``. A release's ``pheno_variable_summaries/`` folder holds
two files for each phenotype table: its data dictionary (``data_dict``) and
its variable report (``var_report``). The report gives each variable's type
as dbGaP calculated it from the data. Both files carry the table's
accession, for example ``pht999999.v1``. A report can start with a
sub-study's accession instead of the release's, so ``release_tables``
matches the files by the table's accession. A few releases list a table's
file twice, as a dated copy or a sub-study's: ``release_tables`` then reads
the release's own file.

NCBI asks scripts to send no more than 3 requests a second. So ``page``,
through which every request goes, sends one at a time, at most that often.
It keeps every page, and reads a kept page again without a request.
"""

import re
import time

from bs4 import BeautifulSoup
from defusedxml import DefusedXmlException, ElementTree

from ai_harmonization.dbgap import parse_dbgap_table
from embedding_model.download import downloaded

STUDIES = "https://ftp.ncbi.nlm.nih.gov/dbgap/studies/"
# NCBI's "Guidelines for Scripting Calls to NCBI Servers" ask for "no more than
# 3 requests every 1 second":
# https://www.ncbi.nlm.nih.gov/home/about/policies/#scripting
REQUEST_INTERVAL = 1 / 3
# When the next request may start, by time.monotonic. page sets it before
# each request: one pace for the whole process, as NCBI's limit is for each
# client, not for each fetch.
_next_request_time = 0.0  # pylint: disable=invalid-name
# Text that every folder page holds. A page without it is not a folder page,
# for example a server's own error page, though served with success.
LIST_MARKER = b"<title>Index of "
# A study's folder, for example "phs999999". The name goes into a file path
# and an address, so a link in another shape is not read as a study.
STUDY_FOLDER = re.compile(r"phs\d+")
# A release's folder: the study, its version and its participant set.
RELEASE_FOLDER = re.compile(r"phs\d+\.v(\d+)\.p(\d+)")
# A table's file, for example "phs999999.v1.pht999999.v1.Exam.data_dict.xml".
# Older releases date the file, as "...data_dict_2011_02_07.xml". The name
# goes into a file path and an address, so a name in another shape, for
# example one with a folder in it, is not read.
TABLE_FILE = re.compile(
    r"phs\d+\.v\d+\.(pht\d+\.v\d+)\.[^/\\]*?(data_dict|var_report)[^/\\]*\.xml"
)
# The date in a dated file's name, for example "2011_02_07".
FILE_DATE = re.compile(r"_(\d{4}_\d{2}_\d{2})\.xml$")


def page(url, path, check):
    """Download a page once, at its turn, and keep it only if ``check`` passes.

    Before a request, ``page`` waits until REQUEST_INTERVAL has passed since
    the last one. A page kept by an earlier fetch is read again without a
    request, so without a wait.

    Args:
        url (str): The page's address.
        path (Path): Where the page is kept.
        check (Callable[[str, bytes], None]): Called with the address and a
            download. It raises if the download is not the page, for example
            check_folder_page.

    Returns:
        bytes: The page.

    Raises:
        ValueError: If ``check`` fails, or the server answers with an HTML page
            where a file is due. The page is not kept, so the next fetch
            downloads it again.
        requests.RequestException: If the server cannot be reached, or
            answers with an error status.
    """
    global _next_request_time  # pylint: disable=global-statement
    if not path.exists():
        time.sleep(max(0.0, _next_request_time - time.monotonic()))
        _next_request_time = time.monotonic() + REQUEST_INTERVAL
    return downloaded(
        url, path, check=lambda file_bytes: check(url, file_bytes)
    ).read_bytes()


def check_folder_page(url, file_bytes):
    """Let page keep only folder pages: raise for a download without LIST_MARKER, which every folder page holds."""
    if LIST_MARKER not in file_bytes:
        raise ValueError(f"{url} returned an unexpected page. Nothing was kept")


def check_table_file(url, file_bytes):
    """Let page keep only table files: raise for any other download.

    A table file is:

    - XML with a ``data_table`` root
    - or a whole file that is not well-formed XML, as dbGaP serves a few, for
      example with an unescaped ``&`` or a byte that is not UTF-8. The file
      is whole when ``<data_table`` is in its first 1,000 bytes and it ends
      with ``</data_table>``.

    A file cut short, an unexpected page, or XML that declares entities
    raises.
    """
    try:
        root = ElementTree.fromstring(file_bytes)
    except DefusedXmlException as error:
        raise ValueError(
            f"{url} returned XML that declares entities ({error}). Nothing was kept"
        ) from error
    except Exception as error:
        if b"<data_table" in file_bytes[:1000] and file_bytes.rstrip().endswith(
            b"</data_table>"
        ):
            return
        raise ValueError(
            f"{url} returned a file that is not XML ({error}). Nothing was kept"
        ) from error
    if root.tag != "data_table":
        raise ValueError(
            f"{url} returned an unexpected file, not a table's XML. Nothing was kept"
        )


def link_names(listing):
    """The names that a folder page links to, without a trailing ``/``."""
    return {
        link["href"].rstrip("/")
        for link in BeautifulSoup(listing, "html.parser").find_all("a", href=True)
    }


def release_url(release_folder):
    """The address of a release's ``pheno_variable_summaries/`` folder."""
    study = release_folder.split(".")[0]
    return f"{STUDIES}{study}/{release_folder}/pheno_variable_summaries/"


def studies(downloads):
    """The studies that dbGaP's study list links to, from its kept page.

    It gives each study's accession, sorted.

    It leaves out a link of another shape, for example a stray file
    ``phs999999.v1.p1`` beside the study folders.

    Args:
        downloads (Path): Where the page is kept, as ``study_list.html``.

    Returns:
        list[str]: The studies' accessions, for example ``phs999999``.

    Raises:
        ValueError: As in ``page``.
        requests.RequestException: As in ``page``.
    """
    listing = page(STUDIES, downloads / "study_list.html", check_folder_page)
    return sorted(name for name in link_names(listing) if STUDY_FOLDER.fullmatch(name))


def releases(study, downloads):
    """The study's releases, oldest first, from its kept folder page.

    Args:
        study (str): The study's accession, for example ``phs999999``.
        downloads (Path): Where the pages are kept, as ``<study>/listing.html``.

    Returns:
        list[str]: The release folders, for example ``phs999999.v1.p1``,
            by their version and then their participant set, as numbers.

    Raises:
        ValueError: As in ``page``.
        requests.RequestException: As in ``page``.
    """
    url = f"{STUDIES}{study}/"
    path = downloads / study / "listing.html"
    listing = page(url, path, check_folder_page)
    release_numbers = {}
    for name in link_names(listing):
        match = RELEASE_FOLDER.fullmatch(name)
        if match:
            release_numbers[name] = (int(match.group(1)), int(match.group(2)))
    return sorted(release_numbers, key=release_numbers.get)


def file_preference(release_folder, name):
    """The rank of a table's file among the files of one kind for one table.

    The release's own file ranks first, then a name without a date, then the
    newest date. For example, in ``phs999999.v2.p1``,
    ``phs999999.v2.pht999999.v1.Exam.data_dict.xml`` ranks before
    ``phs999999.v2.pht999999.v1.Exam.data_dict_2011_02_07.xml``, and both
    before a sub-study's ``phs999998.v1.pht999999.v1.Exam.data_dict.xml``.

    Args:
        release_folder (str): The release's folder, for example
            ``phs999999.v2.p1``.
        name (str): The file's name, in TABLE_FILE's shape.

    Returns:
        tuple[bool, bool, str]: Whether the name starts with the release's
            own study and version, whether it has no date, and its date. The
            higher tuple ranks first.
    """
    own_prefix = ".".join(release_folder.split(".")[:2]) + "."
    date = FILE_DATE.search(name)
    return name.startswith(own_prefix), date is None, date.group(1) if date else ""


def release_tables(release_folder, downloads):
    """A release's phenotype tables, each with its files' names, from its kept folder page.

    It gives each table's data dictionary and its variable report, if the
    release publishes one. Of several files of one kind for one table, it
    gives the one that file_preference ranks first.

    It leaves out every link in another shape than TABLE_FILE, for example a
    stylesheet or the parent folder.

    Args:
        release_folder (str): The release's folder, for example
            ``phs999999.v1.p1``.
        downloads (Path): Where the pages are kept, as
            ``<release folder>/listing.html``.

    Returns:
        dict[str, dict[str, str]]: By the table's accession, for example
            ``pht999999.v1``, its files' names by their kind, ``data_dict``
            or ``var_report``.

    Raises:
        ValueError: As in ``page``.
        requests.RequestException: As in ``page``. A release without
            phenotype tables has no ``pheno_variable_summaries/``, so its
            page is not found (404).
    """
    url = release_url(release_folder)
    listing = page(url, downloads / release_folder / "listing.html", check_folder_page)
    candidate_files = {}
    for name in sorted(link_names(listing)):
        match = TABLE_FILE.fullmatch(name)
        if match:
            candidate_files.setdefault(match.group(1), {}).setdefault(
                match.group(2), []
            ).append(name)
    return {
        table: {
            kind: max(
                names, key=lambda file_name: file_preference(release_folder, file_name)
            )
            for kind, names in kinds.items()
        }
        for table, kinds in candidate_files.items()
    }


def table_variables(dictionary, report):
    """A phenotype table's variables, as ``parse_dbgap_table`` reads its two files.

    It gives each variable's accession, name, description, type and coded
    values, in the dictionary's order. The type is the one that
    ``resolve_variable_type`` gives: dbGaP's calculated type, from the
    report, where it says more than ``string``.

    Args:
        dictionary (Path): The table's data dictionary.
        report (Path | None): The table's variable report, or None.

    Returns:
        tuple[str, list[dict]]: The table's accession, for example
            ``pht999999.v1``, and its variables, each with ``accession``, for
            example ``phv99999901.v1``, ``name``, ``description``, ``type``
            and ``values``, a list of labels.

    Raises:
        xml.etree.ElementTree.ParseError: If the dictionary is not
            well-formed XML.
    """
    table_id, model = parse_dbgap_table(
        str(dictionary), str(report) if report else None
    )
    return table_id, [
        {
            "accession": (prop.additional_metadata or {}).get("variable_id") or "",
            "name": prop.name,
            "description": prop.description,
            "type": prop.type,
            "values": prop.values or [],
        }
        for prop in model.nodes[0].properties
    ]


def table_files(release_folder, file_names, downloads):
    """Download a table's data dictionary and variable report once, and give their paths.

    Args:
        release_folder (str): The release's folder, for example
            ``phs999999.v1.p1``.
        file_names (dict[str, str]): The table's files' names by their kind,
            from release_tables.
        downloads (Path): Where the files are kept, in ``<release folder>/``.

    Returns:
        tuple[Path | None, Path | None]: The data dictionary and the variable
            report, or None for a file that ``file_names`` does not name.

    Raises:
        ValueError: If a download fails check_table_file, or as in
            ``page``. Nothing is kept.
        requests.RequestException: As in ``page``.
    """
    paths = {}
    for kind, name in file_names.items():
        url = release_url(release_folder) + name
        paths[kind] = downloads / release_folder / name
        page(url, paths[kind], check_table_file)
    return paths.get("data_dict"), paths.get("var_report")
