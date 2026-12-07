"""Tests for embedding_model.dbgap: dbGaP's study folders, read at NCBI's pace."""

import pytest

from embedding_model import dbgap


def folder_page(folder, names):
    """A folder page of dbGaP's FTP site, in the shape of its Apache index pages, linking to each name."""
    parent = folder.rsplit("/", 1)[0]
    links = "".join(
        f'<a href="{name}">{name}</a>{" " * 8}2026-08-04 12:50  1.2K\n'
        for name in names
    )
    return (
        '<!DOCTYPE HTML PUBLIC "-//W3C//DTD HTML 3.2 Final//EN">\n<html>\n'
        f" <head>\n  <title>Index of {folder}</title>\n </head>\n <body>\n"
        f"<h1>Index of {folder}</h1>\n"
        "<pre>Name                    Last modified      Size  <hr>"
        f'<a href="{parent}/">Parent Directory</a>                             -\n'
        f"{links}<hr></pre>\n</body></html>\n"
    ).encode()


def served(pages, fetched):
    """A stand-in for ``downloaded`` that keeps each URL's page, records the URL, or raises its error."""

    def downloaded(url, path, check=None):
        """Keep the page served for a URL, unless kept already, as a real download does."""
        if path.exists():
            return path
        fetched.append(url)
        page = pages[url]
        if isinstance(page, Exception):
            raise page
        if check is not None:
            check(page)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(page)
        return path

    return downloaded


STUDIES_FOLDER = "/dbgap/studies"
STUDY_FOLDER = f"{STUDIES_FOLDER}/phs999999"
RELEASE = "phs999999.v10.p2"
RELEASE_FOLDER = f"{STUDY_FOLDER}/{RELEASE}/pheno_variable_summaries"
DICTIONARY_FILE = "phs999999.v10.pht999999.v1.Exam.data_dict.xml"
# A sub-study's report carries the sub-study's accession, not the release's.
REPORT_FILE = "phs999998.v3.pht999999.v1.p2.Exam.var_report.xml"
DATED_DICTIONARY_FILE = "phs999999.v10.pht999998.v2.Visit.data_dict_2011_02_07.xml"
# A server's error answer for a file: XML, so the download helper, which
# refuses an HTML page where a file is due, passes it on to the check.
ERROR_XML = (
    b'<?xml version="1.0"?><Error><Code>ServiceUnavailable</Code>'
    b"<Message>The service is down for maintenance.</Message></Error>"
)
MAINTENANCE_PAGE = (
    b"<html><head><title>Scheduled maintenance</title></head>"
    b"<body>The service is down for maintenance.</body></html>"
)


@pytest.fixture
def fetched(monkeypatch):
    """The URLs that the stand-in for ``downloaded`` served, in order. Set the pages with ``serve``."""
    urls = []
    monkeypatch.setattr(dbgap, "downloaded", served({}, urls))
    return urls


def serve(monkeypatch, pages, fetched):
    """Serve ``pages`` from now on, recording each request in ``fetched``."""
    monkeypatch.setattr(dbgap, "downloaded", served(pages, fetched))


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    """page's waits take no time, and its pace starts afresh in each test."""
    monkeypatch.setattr(dbgap.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(dbgap, "_next_request_time", 0.0)


class TestPage:
    """page: a page downloaded once, at its turn."""

    def test_a_request_waits_for_the_rest_of_the_interval(
        self, monkeypatch, fetched, tmp_path
    ):
        """The first request does not wait. The next waits until a third of a second after the first.

        The fake clock starts at 100 seconds, after page's first allowed time,
        0, so the first request waits 0. It takes 0.1 seconds, so the second
        request waits the rest: 1 / 3 - 0.1 seconds.
        """
        clock = {"now": 100.0}
        waits = []

        def sleep(seconds):
            """Record the wait, and move the clock on by it."""
            waits.append(seconds)
            clock["now"] += seconds

        monkeypatch.setattr(dbgap.time, "monotonic", lambda: clock["now"])
        monkeypatch.setattr(dbgap.time, "sleep", sleep)
        study_url = f"{dbgap.STUDIES}phs999999/"
        serve(
            monkeypatch,
            {
                dbgap.STUDIES: folder_page(STUDIES_FOLDER, ["phs999999/"]),
                study_url: folder_page(STUDY_FOLDER, ["phs999999.v1.p1/"]),
            },
            fetched,
        )
        dbgap.page(dbgap.STUDIES, tmp_path / "study_list.html", dbgap.check_folder_page)
        clock["now"] += 0.1
        dbgap.page(
            study_url, tmp_path / "phs999999" / "listing.html", dbgap.check_folder_page
        )
        assert waits == [0.0, pytest.approx(1 / 3 - 0.1)]

    def test_a_kept_page_is_read_without_a_wait(self, monkeypatch, fetched, tmp_path):
        """page waits only before a request: a page kept by an earlier fetch needs none."""
        kept_page = tmp_path / "phs999999" / "listing.html"
        kept_page.parent.mkdir()
        kept_page.write_bytes(folder_page(STUDY_FOLDER, ["phs999999.v1.p1/"]))
        waits = []
        monkeypatch.setattr(dbgap.time, "sleep", waits.append)
        page_bytes = dbgap.page(
            f"{dbgap.STUDIES}phs999999/", kept_page, dbgap.check_folder_page
        )
        assert page_bytes == kept_page.read_bytes()
        assert waits == []
        assert fetched == []


class TestStudies:
    """The studies, from dbGaP's study list."""

    def test_the_study_list_gives_its_studies(self, monkeypatch, fetched, tmp_path):
        """studies gives the studies, sorted, and no link of another shape.

        The parent folder's link, a stray file ``phs999997.v1.p1`` (dbGaP's
        list has one such file) and a link that would leave the downloads
        folder are not studies.
        """
        study_list = folder_page(
            STUDIES_FOLDER,
            ["phs999999/", "phs999998/", "phs999997.v1.p1", "phs999999/../../x/"],
        )
        serve(monkeypatch, {dbgap.STUDIES: study_list}, fetched)
        assert dbgap.studies(tmp_path) == ["phs999998", "phs999999"]
        assert (tmp_path / "study_list.html").read_bytes() == study_list


class TestReleases:
    """A study's releases, from its folder page."""

    def test_releases_are_sorted_by_their_numbers(self, monkeypatch, fetched, tmp_path):
        """v10 comes after v9, as numbers, not before v2, as text. Other links are not releases.

        The page also links to the study's ``analyses/`` folder, and to the
        parent folder.
        """
        serve(
            monkeypatch,
            {
                f"{dbgap.STUDIES}phs999999/": folder_page(
                    STUDY_FOLDER,
                    [
                        "phs999999.v2.p1/",
                        "phs999999.v10.p2/",
                        "phs999999.v9.p1/",
                        "analyses/",
                    ],
                )
            },
            fetched,
        )
        assert dbgap.releases("phs999999", tmp_path) == [
            "phs999999.v2.p1",
            "phs999999.v9.p1",
            "phs999999.v10.p2",
        ]


class TestReleaseTables:
    """A release's tables, from its ``pheno_variable_summaries/`` folder page."""

    def test_files_match_by_the_tables_accession(self, monkeypatch, fetched, tmp_path):
        """A dictionary and a sub-study's report match by ``pht999999.v1``. A table can lack its report.

        A dated name, as older releases have, matches by its table's
        accession too. The stylesheets are not table files.
        """
        serve(
            monkeypatch,
            {
                dbgap.release_url(RELEASE): folder_page(
                    RELEASE_FOLDER,
                    [
                        DICTIONARY_FILE,
                        REPORT_FILE,
                        DATED_DICTIONARY_FILE,
                        "datadict_v2.xsl",
                    ],
                )
            },
            fetched,
        )
        assert dbgap.release_tables(RELEASE, tmp_path) == {
            "pht999999.v1": {"data_dict": DICTIONARY_FILE, "var_report": REPORT_FILE},
            "pht999998.v2": {"data_dict": DATED_DICTIONARY_FILE},
        }

    def test_of_several_files_of_one_kind_the_releases_own_is_read(
        self, monkeypatch, fetched, tmp_path
    ):
        """Of a table's files of one kind, the release's own comes first, then an undated name, then the newest date.

        A few releases list a table's file more than once, as a dated copy or
        a sub-study's copy. Each rule decides one pair here:

        - pht999997.v1's dictionary: the release's own dated file, not the
          sub-study's undated one
        - its report: the sub-study's undated file, not its dated one
        - pht999996.v1's dictionary: the newer of the release's two dated files
        """
        own_dictionary = "phs999999.v10.pht999997.v1.Labs.data_dict_2011_02_07.xml"
        sub_study_report = "phs999998.v3.pht999997.v1.p2.Labs.var_report.xml"
        newer_dictionary = "phs999999.v10.pht999996.v1.Diet.data_dict_2011_02_07.xml"
        serve(
            monkeypatch,
            {
                dbgap.release_url(RELEASE): folder_page(
                    RELEASE_FOLDER,
                    [
                        own_dictionary,
                        "phs999998.v3.pht999997.v1.Labs.data_dict.xml",
                        sub_study_report,
                        "phs999998.v3.pht999997.v1.p2.Labs.var_report_2012_02_27.xml",
                        "phs999999.v10.pht999996.v1.Diet.data_dict_2008_11_26.xml",
                        newer_dictionary,
                    ],
                )
            },
            fetched,
        )
        assert dbgap.release_tables(RELEASE, tmp_path) == {
            "pht999997.v1": {
                "data_dict": own_dictionary,
                "var_report": sub_study_report,
            },
            "pht999996.v1": {"data_dict": newer_dictionary},
        }

    def test_a_link_of_another_shape_is_not_a_table_file(
        self, monkeypatch, fetched, tmp_path
    ):
        """A link such as ``../<dictionary>`` would leave the downloads folder, so it is not read."""
        serve(
            monkeypatch,
            {
                dbgap.release_url(RELEASE): folder_page(
                    RELEASE_FOLDER, [f"../{DICTIONARY_FILE}", REPORT_FILE]
                )
            },
            fetched,
        )
        assert dbgap.release_tables(RELEASE, tmp_path) == {
            "pht999999.v1": {"var_report": REPORT_FILE}
        }

    def test_a_folder_page_that_is_another_page_is_not_kept(
        self, monkeypatch, fetched, tmp_path
    ):
        """A maintenance page served for a folder page raises, and nothing is kept."""
        serve(monkeypatch, {dbgap.release_url(RELEASE): MAINTENANCE_PAGE}, fetched)
        with pytest.raises(ValueError, match="unexpected page"):
            dbgap.release_tables(RELEASE, tmp_path)
        assert not (tmp_path / RELEASE / "listing.html").exists()


class TestTableFiles:
    """A table's data dictionary and variable report, downloaded once."""

    def test_a_table_without_a_report(self, monkeypatch, fetched, tmp_path):
        """table_files gives the dictionary's path and None for the report, after one request."""
        url = dbgap.release_url(RELEASE) + DATED_DICTIONARY_FILE
        serve(
            monkeypatch,
            {url: b'<?xml version="1.0"?><data_table id="pht999998.v2"></data_table>'},
            fetched,
        )
        dictionary, report = dbgap.table_files(
            RELEASE, {"data_dict": DATED_DICTIONARY_FILE}, tmp_path
        )
        assert dictionary == tmp_path / RELEASE / DATED_DICTIONARY_FILE
        assert report is None
        assert fetched == [url]

    @pytest.mark.parametrize(
        ("served_page", "message"),
        [
            (ERROR_XML, "unexpected file"),
            (
                b'<?xml version="1.0"?><data_table id="pht999999.v1"><variable',
                "not XML",
            ),
            (
                b'<?xml version="1.0"?><!DOCTYPE data_table [<!ENTITY a "abcd">]>'
                b'<data_table id="pht999999.v1">&a;</data_table>',
                "declares entities",
            ),
        ],
    )
    def test_a_download_that_is_not_a_table_file_is_not_kept(
        self, served_page, message, monkeypatch, fetched, tmp_path
    ):
        """A server's error answer, a file cut short, or XML that declares entities raises, and nothing is kept.

        So the next fetch asks for the file again.
        """
        url = dbgap.release_url(RELEASE) + DICTIONARY_FILE
        serve(monkeypatch, {url: served_page}, fetched)
        with pytest.raises(ValueError, match=message):
            dbgap.table_files(RELEASE, {"data_dict": DICTIONARY_FILE}, tmp_path)
        assert not (tmp_path / RELEASE / DICTIONARY_FILE).exists()

    def test_a_whole_file_is_kept_though_it_is_not_well_formed(
        self, monkeypatch, fetched, tmp_path
    ):
        """A whole report with an unescaped ``&`` in an attribute is kept, as dbGaP serves it."""
        url = dbgap.release_url(RELEASE) + REPORT_FILE
        served_report = (
            b'<?xml version="1.0"?><data_table id="pht999999.v1"><variable'
            b' var_name="ANCESTRY"><example code="1=French & German"/></variable>'
            b"</data_table>\n"
        )
        serve(monkeypatch, {url: served_report}, fetched)
        dbgap.table_files(RELEASE, {"var_report": REPORT_FILE}, tmp_path)
        assert (tmp_path / RELEASE / REPORT_FILE).read_bytes() == served_report
