"""Tests for embedding_model.sources: each reader on small fictional files."""

import hashlib
import io
import json
import re
import zipfile
from unittest.mock import MagicMock

import pandas as pd
import pytest
import requests
from defusedxml import DefusedXmlException

from embedding_model import dbgap as dbgap_folders
from embedding_model import download, manifests, sources
from embedding_model.__main__ import main
from embedding_model.sources import (
    cadsr,
    cde,
    cdisc,
    common,
    dbgap,
    gwas,
    loinc,
    ncit,
    nhanes,
    obo,
    owl,
    phenx,
)

NCIT = "http://ncicb.nci.nih.gov/xml/owl/EVS/Thesaurus.owl#"
OBO = "http://purl.obolibrary.org/obo/"
EFO = "http://www.ebi.ac.uk/efo/"


def rdf(body, header=""):
    """An RDF/XML document with the namespaces the readers use."""
    return f"""<?xml version="1.0"?>
<rdf:RDF xmlns="{NCIT}"
     xmlns:obo="{OBO}"
     xmlns:owl="http://www.w3.org/2002/07/owl#"
     xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
     xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#"
     xmlns:oboInOwl="http://www.geneontology.org/formats/oboInOwl#"
     xmlns:dcterms="http://purl.org/dc/terms/">
    <owl:Ontology rdf:about="{OBO}abcd.owl">{header}</owl:Ontology>
{body}
</rdf:RDF>""".encode()


def served(pages):
    """A stand-in for ``downloaded`` that writes each URL's page, or raises its error."""

    def downloaded(url, path, check=None, **request):
        """Keep the page served for a URL, unless kept already, as a real download does."""
        if path.exists():
            return path
        page = pages[url]
        if isinstance(page, Exception):
            raise page
        if check is not None:
            check(page)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(page)
        return path

    return downloaded


def http_error(status):
    """The error ``requests`` raises for an answer with an error status."""
    response = requests.Response()
    response.status_code = status
    return requests.HTTPError(f"{status} error", response=response)


def axiom(source, prop, target, annotations):
    """An owl:Axiom annotating one statement."""
    return f"""    <owl:Axiom>
        <owl:annotatedSource rdf:resource="{source}"/>
        <owl:annotatedProperty rdf:resource="{prop}"/>
        <owl:annotatedTarget>{target}</owl:annotatedTarget>
        {annotations}
    </owl:Axiom>"""


class TestOwl:
    """Reading statements and axioms from an OWL file."""

    def test_statements_keep_exact_text_and_defined_parents(self):
        """read_owl keeps the text as written, and an intersection's named members as parents."""
        document = rdf(
            f"""    <owl:Class rdf:about="{NCIT}C900002">
        <P90>Abcd </P90>
        <rdfs:subClassOf rdf:resource="{NCIT}C900001"/>
        <owl:equivalentClass>
            <owl:Class>
                <owl:intersectionOf rdf:parseType="Collection">
                    <rdf:Description rdf:about="{NCIT}C900003"/>
                    <owl:Restriction>
                        <owl:onProperty rdf:resource="{NCIT}R1"/>
                        <owl:someValuesFrom rdf:resource="{NCIT}C900004"/>
                    </owl:Restriction>
                </owl:intersectionOf>
            </owl:Class>
        </owl:equivalentClass>
    </owl:Class>"""
        )
        found = owl.read_owl(io.BytesIO(document))
        values = owl.grouped(found["classes"][NCIT + "C900002"])
        assert values["{" + NCIT + "}P90"] == ["Abcd "]
        assert values[owl.DEFINED_PARENT] == [NCIT + "C900003"]
        assert values[owl.RDFS + "subClassOf"] == [NCIT + "C900001"]

    def test_an_entity_declaration_is_refused(self):
        """read_owl refuses a file that declares an entity, here one that points to a file."""
        document = rdf("").replace(
            b'<?xml version="1.0"?>',
            b'<?xml version="1.0"?>\n<!DOCTYPE rdf:RDF [<!ENTITY abcd SYSTEM "file:///abcd">]>',
        )
        with pytest.raises(DefusedXmlException):
            owl.read_owl(io.BytesIO(document))

    def test_axioms_keep_every_annotation(self):
        """read_owl keeps both axioms on one statement, and both term types of the second axiom."""
        source, prop = NCIT + "C900001", NCIT + "P90"
        document = rdf(
            "\n".join(
                [
                    f'    <owl:Class rdf:about="{source}"><P90>Abcd</P90></owl:Class>',
                    axiom(source, prop, "Abcd", "<P383>PT</P383><P384>NCI</P384>"),
                    axiom(source, prop, "Abcd", "<P383>SY</P383><P383>AB</P383>"),
                ]
            )
        )
        found = owl.read_owl(io.BytesIO(document))
        axioms = found["axioms"][(source, prop, "Abcd")]
        assert [a["{" + NCIT + "}P383"] for a in axioms] == [["PT"], ["SY", "AB"]]


def ncit_document():
    """A fictional NCIt release: properties, a value list and five concepts."""
    ns = NCIT

    def prop(code, name):
        """An annotation property of NCIt, with its preferred name."""
        return f"""    <owl:AnnotationProperty rdf:about="{NCIT}{code}">
        <P108>{name}</P108>
    </owl:AnnotationProperty>"""

    return rdf(
        "\n".join(
            [
                prop("A90", "Has_ABCD_Value"),
                prop("A91", "Is_Value_For_ABCD"),
                f"""    <owl:Class rdf:about="{ns}C900001">
        <P108>Abcd Root</P108>
    </owl:Class>
    <owl:Class rdf:about="{ns}C900002">
        <rdfs:subClassOf rdf:resource="{ns}C900001"/>
        <P108>Abcd Measurement</P108>
        <P107>Abcd Display</P107>
        <P107>Abcd Display Two</P107>
        <P90>Abcd</P90>
        <P90>Abcd </P90>
        <P97>An abcd measure.</P97>
        <A8 rdf:resource="{ns}C900005"/>
        <A90 rdf:resource="{ns}C900003"/>
    </owl:Class>
    <owl:Class rdf:about="{ns}C900003">
        <P108>Efgh Value</P108>
        <A91 rdf:resource="{ns}C900002"/>
    </owl:Class>
    <owl:Class rdf:about="{ns}C900004">
        <P108>Old Abcd</P108>
        <P310>Retired_Concept</P310>
    </owl:Class>
    <owl:Class rdf:about="{ns}C900005">
        <P108>Abcd Subset</P108>
    </owl:Class>""",
                axiom(
                    ns + "C900002",
                    ns + "P90",
                    "Abcd",
                    "<P383>DN</P383><P384>ABCD</P384>",
                ),
                axiom(
                    ns + "C900002",
                    ns + "P90",
                    "Abcd ",
                    "<P383>PT</P383><P384>NCI</P384>",
                ),
                axiom(
                    ns + "C900002", ns + "P97", "An abcd measure.", "<P378>NCI</P378>"
                ),
            ]
        )
    )


class TestNcit:
    """NCIt's tables, and the replacements in its history file."""

    def test_concepts_synonyms_definitions_and_values(self):
        """read_ncit keeps each FULL_SYN's own axiom, and each value list's association."""
        tables = ncit.read_ncit(io.BytesIO(ncit_document()))
        concept = tables["concepts"].set_index("code").loc["C900002"]
        assert concept.display_names == "Abcd Display|Abcd Display Two"
        assert concept.parents == "C900001"
        assert concept.subsets == "Abcd Subset"
        synonyms = tables["synonyms"]
        assert sorted(zip(synonyms.name, synonyms.term_type, synonyms.source)) == [
            ("Abcd", "DN", "ABCD"),
            ("Abcd", "PT", "NCI"),
        ]
        assert tables["definitions"].to_dict("records") == [
            {
                "code": "C900002",
                "definition": "An abcd measure.",
                "kind": "DEFINITION",
                "source": "NCI",
            }
        ]
        assert tables["values"].to_dict("records") == [
            {
                "code": "C900002",
                "association": "Has_ABCD_Value",
                "value_code": "C900003",
                "value": "Efgh Value",
            }
        ]
        assert (
            tables["concepts"].set_index("code").loc["C900004"].status
            == "Retired_Concept"
        )

    def test_a_kept_zip_without_its_owl_file_names_the_fix(self, tmp_path):
        """fetch_source names a kept release zip that holds no .owl file, and says what to do."""
        with zipfile.ZipFile(tmp_path / "Thesaurus_99.01d.OWL.zip", "w") as bundle:
            bundle.writestr("readme.txt", "abcd")
        manifest = {"sources": [{"name": ncit.RELEASE, "version": "99.01d"}]}
        with pytest.raises(ValueError, match="holds no .owl file. Delete it"):
            ncit.fetch_source(tmp_path, manifest)

    def test_a_merge_names_a_replacement_and_a_retire_its_old_parent(self, tmp_path):
        """replacements takes the survivor of a merge record as the replacement.

        A retire record gives no replacement.
        """
        path = history_zip(
            tmp_path,
            [
                "C900004||merge|01-Jan-26|C900002|",
                "C900002||merge|01-Jan-26|C900002|",
                "C900004||retire|01-Jan-26|null|",
                "C900006||retire|02-Jan-26|C900001|",
                "C900008||create|01-Jan-20|null|",
            ],
        )
        frame = ncit.replacements(
            ["C900004", "C900006"],
            ncit.read_history(path),
            {"C900001": "Abcd", "C900002": "Abcd Measurement"},
        )
        assert frame.values.tolist() == [
            ["C900004", "merge", "2026-01-01", "C900002", "Abcd Measurement"],
            ["C900004", "retire", "2026-01-01", "", ""],
            ["C900006", "retire", "2026-01-02", "", ""],
        ]

    def test_a_history_file_of_another_shape_is_refused(self, tmp_path):
        """read_history refuses a zip without a history file.

        It also refuses lines with another number of fields.
        """
        with zipfile.ZipFile(tmp_path / "empty.zip", "w") as bundle:
            bundle.writestr("readme.md", "abcd")
        with pytest.raises(ValueError, match="holds no history file. Delete it"):
            ncit.read_history(tmp_path / "empty.zip")
        path = history_zip(tmp_path, ["C900004|merge|01-Jan-26|C900002"])
        with pytest.raises(ValueError, match="has 6 fields"):
            ncit.read_history(path)


def history_zip(folder, lines):
    """A fictional history file of an NCIt release, zipped as EVS publishes it."""
    path = folder / "subset_cumulative_history_99.01d.zip"
    with zipfile.ZipFile(path, "w") as bundle:
        bundle.writestr("subset_cumulative_history_99.01d.txt", "\n".join(lines) + "\n")
    return path


def obo_document():
    """A fictional ontology's base file, with a term of another ontology."""
    abcd, efgh = OBO + "ABCD_0000001", OBO + "ABCD_0000002"
    synonym = "{http://www.geneontology.org/formats/oboInOwl#}hasExactSynonym"[
        1:
    ].replace("}", "")
    return rdf(
        "\n".join(
            [
                f"""    <owl:Class rdf:about="{abcd}">
        <rdfs:label>abcd level</rdfs:label>
        <obo:IAO_0000115>The level of abcd.</obo:IAO_0000115>
        <oboInOwl:hasExactSynonym>ABCD</oboInOwl:hasExactSynonym>
        <oboInOwl:hasRelatedSynonym>abcd amount</oboInOwl:hasRelatedSynonym>
    </owl:Class>
    <owl:Class rdf:about="{efgh}">
        <rdfs:label>obsolete efgh level</rdfs:label>
        <owl:deprecated rdf:datatype="http://www.w3.org/2001/XMLSchema#boolean">true</owl:deprecated>
        <obo:IAO_0100001 rdf:resource="{abcd}"/>
    </owl:Class>
    <owl:Class rdf:about="{OBO}EFGH_0000001">
        <rdfs:label>another ontology's term</rdfs:label>
    </owl:Class>
    <owl:Class rdf:about="{OBO}ABCD_0000003"/>
    <owl:Class rdf:about="{OBO}ABCD_0000005">
        <rdfs:label>obsolete Obsoleted abcd use</rdfs:label>
        <owl:deprecated rdf:datatype="http://www.w3.org/2001/XMLSchema#boolean">true</owl:deprecated>
    </owl:Class>
    <owl:Class rdf:about="{OBO}ABCD_0000004">
        <owl:deprecated rdf:datatype="http://www.w3.org/2001/XMLSchema#boolean">true</owl:deprecated>
        <obo:IAO_0100001 rdf:resource="{abcd}"/>
    </owl:Class>""",
                axiom(
                    abcd,
                    synonym,
                    "ABCD",
                    f'<oboInOwl:hasSynonymType rdf:resource="{OBO}OMO_0003000"/>',
                ),
            ]
        ),
        header=(
            '<dcterms:license rdf:resource="http://creativecommons.org/licenses/by/4.0/"/>'
            f'<owl:versionIRI rdf:resource="{OBO}abcd/releases/2026-01-01/abcd.owl"/>'
        ),
    )


class TestObo:
    """The OBO Foundry ontologies' terms, and their releases and licenses."""

    def test_own_terms_with_synonyms_types_and_replacements(self, monkeypatch):
        """read_ontology reads only the ontology's own terms.

        An obsolete term keeps its replacement, with a label or without one.
        """
        monkeypatch.setitem(obo.ONTOLOGIES, "abcd", ("ABCD", None, None))
        tables, stated = obo.read_ontology(io.BytesIO(obo_document()), "abcd")
        terms = tables["terms"].set_index("id")
        assert sorted(terms.index) == [
            "ABCD:0000001",
            "ABCD:0000002",
            "ABCD:0000004",
            "ABCD:0000005",
        ]
        assert terms.loc["ABCD:0000005", "label"] == "abcd use"
        assert terms.loc["ABCD:0000004", "label"] == ""
        assert terms.loc["ABCD:0000004", "replaced_by"] == "ABCD:0000001"
        assert terms.loc["ABCD:0000002", "label"] == "efgh level"
        assert terms.loc["ABCD:0000002", "obsolete"]
        assert terms.loc["ABCD:0000002", "replaced_by"] == "ABCD:0000001"
        synonyms = tables["synonyms"].set_index("name")
        assert synonyms.loc["ABCD", "synonym_types"] == "OMO:0003000"
        assert synonyms.loc["abcd amount", "scope"] == "RELATED"
        assert tables["definitions"].definition.tolist() == ["The level of abcd."]
        assert stated == {
            "license": "http://creativecommons.org/licenses/by/4.0/",
            "release": "2026-01-01",
        }

    @pytest.mark.parametrize(
        "stated, expected",
        [
            ("https://creativecommons.org/licenses/by/4.0/", "CC-BY-4.0"),
            ("https://hpo.jax.org/app/license", "LicenseRef-HPO"),
            ("", "NONE"),
        ],
    )
    def test_a_stated_license_becomes_its_spdx_expression(self, stated, expected):
        """spdx_license gives a file's license as SPDX, and NONE for a file that states none."""
        assert obo.spdx_license(stated, "abcd") == expected

    def test_an_unknown_license_stops_the_fetch(self):
        """spdx_license names a license that LICENSE_IDS does not know, and says what to do."""
        with pytest.raises(ValueError, match="abcd file states the license .*Add"):
            obo.spdx_license("https://abcd.org/license", "abcd")

    def test_short_ids(self):
        """short_id turns IRIs into OBO short ids, and a local synonym type into its name."""
        assert obo.short_id(OBO + "HP_0000001") == "HP:0000001"
        assert obo.short_id(OBO + "hp#layperson") == "layperson"

    def test_fetch_records_each_release_and_license(self, monkeypatch, tmp_path):
        """fetch_source records each release, and the license that its file states.

        A dated release keeps its pin, and an undated release takes its file's date.
        """
        monkeypatch.setattr(
            obo,
            "ONTOLOGIES",
            {
                "abcd": ("ABCD", "{purl}/abcd/releases/{date}/abcd-base.owl", None),
                "efgh": ("EFGH", None, "{purl}/efgh.owl"),
            },
        )
        cc0 = "http://creativecommons.org/publicdomain/zero/1.0/"
        efgh = rdf(
            f"""<owl:Class rdf:about="{OBO}EFGH_0000001"><rdfs:label>efgh</rdfs:label></owl:Class>
    <owl:Class rdf:about="{OBO}EFGH_0000002">
        <rdfs:label>obsolete efgh use</rdfs:label>
        <rdfs:subClassOf rdf:resource="{obo.OBSOLETE_CLASS}"/>
    </owl:Class>""",
            header=(
                f'<owl:versionIRI rdf:resource="{OBO}efgh/releases/2026-02-02/efgh.owl"/>'
                f'<obo:terms_license rdf:resource="{cc0}"/>'
            ),
        )
        dated = f"{obo.DOWNLOAD_BASE}/abcd/releases/2026-01-01/abcd-base.owl"
        monkeypatch.setattr(
            obo,
            "downloaded",
            served({dated: obo_document(), f"{obo.DOWNLOAD_BASE}/efgh.owl": efgh}),
        )
        manifest = {
            "sources": [
                {"name": "ABCD release", "version": "2026-01-01"},
                {"name": "EFGH release"},
            ]
        }
        tables, found, counts = obo.fetch_source(tmp_path, manifest)
        assert counts == {"terms": {"abcd": 4, "efgh": 2}}
        assert tables["terms"].id.tolist() == [
            "ABCD:0000001",
            "ABCD:0000002",
            "ABCD:0000004",
            "ABCD:0000005",
            "EFGH:0000001",
            "EFGH:0000002",
        ]
        efgh_use = tables["terms"].set_index("id").loc["EFGH:0000002"]
        assert efgh_use.obsolete and efgh_use.label == "efgh use"
        assert [(s["version"], s["license"]) for s in found] == [
            ("2026-01-01", "CC-BY-4.0"),
            ("2026-02-02", "CC0-1.0"),
        ]
        assert "fetched" in found[1] and "fetched" not in found[0]
        assert [s["role"] for s in found] == ["release", "service"]


def csv_bytes(rows):
    """A CSV file's bytes from a list of dicts."""
    return pd.DataFrame(rows).to_csv(index=False).encode()


FORM_ROW = {
    "ParentLoinc": "99999-3",
    "SEQUENCE": "1",
    "DisplayNameForForm": "Abcd?",
    "EXTERNAL_COPYRIGHT_NOTICE": "",
    "AdditionalCopyright": "",
}


def loinc_zip(extra_code_columns=None):
    """A fictional LOINC release with the five tables read, and a SNOMED column.

    Each code row also has the columns of ``extra_code_columns``, with their values.
    """
    code = {**dict.fromkeys(loinc.TABLES["codes"][1], ""), **(extra_code_columns or {})}
    rows = {
        "LoincTable/Loinc.csv": [
            {**code, "LOINC_NUM": "99999-1", "STATUS": "ACTIVE", "LONG_COMMON_NAME": "Abcd [Mass]"},
            {**code, "LOINC_NUM": "99999-2", "STATUS": "ACTIVE", "EXTERNAL_COPYRIGHT_NOTICE": "Abcd Inc."},
            {**code, "LOINC_NUM": "99999-5", "STATUS": "ACTIVE", "LONG_COMMON_NAME": "Efgh, in a closed panel only"},
        ],
        "LoincTable/MapTo.csv": [{"LOINC": "99999-2", "MAP_TO": "99999-1", "COMMENT": ""}],
        "AccessoryFiles/PanelsAndForms/PanelsAndForms.csv": [
            {**FORM_ROW, "ID": "1", "ParentId": "1", "Loinc": "99999-3"},
            {**FORM_ROW, "ID": "2", "ParentId": "1", "Loinc": "99999-1"},
            {**FORM_ROW, "ID": "3", "ParentId": "1", "Loinc": "99999-2"},
            {**FORM_ROW, "ID": "4", "ParentId": "1", "Loinc": "99999-4",
             "AdditionalCopyright": "Copyright Abcd Inc."},
            {**FORM_ROW, "ID": "5", "ParentId": "4", "Loinc": "99999-5"},
            {**FORM_ROW, "ID": "6", "ParentId": "5", "Loinc": "99999-1"},
        ],
        "AccessoryFiles/AnswerFile/AnswerList.csv": [
            {"AnswerListId": "LL9999-1", "AnswerListName": "Abcd", "AnswerStringId": "LA9999-1",
             "LocalAnswerCode": "1", "SequenceNumber": "1", "DisplayText": "Yes",
             "Description": "", "ExtCodeDisplayName": "a SNOMED CT name"}
        ],
        "AccessoryFiles/AnswerFile/LoincAnswerListLink.csv": [
            {"LoincNumber": "99999-1", "AnswerListId": "LL9999-1",
             "AnswerListLinkType": "EXAMPLE", "ApplicableContext": ""}
        ],
    }  # fmt: skip
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        for name, table in rows.items():
            bundle.writestr(f"Loinc_9.99/{name}", csv_bytes(table))
    return buffer.getvalue()


class TestLoinc:
    """LOINC's tables, its restriction fields, and how its zip is obtained."""

    def test_named_columns_only_and_notices_close(self):
        """read_release never reads SNOMED CT columns, and notices close items.

        A notice closes a code, a form row and a panel's rows.
        """
        tables = loinc.read_release(io.BytesIO(loinc_zip()))
        assert "ExtCodeDisplayName" not in tables["answers"].columns
        assert tables["codes"].set_index("LOINC_NUM").open.to_dict() == {
            "99999-1": True,
            "99999-2": False,
            "99999-5": False,
        }
        assert tables["map_to"].MAP_TO.tolist() == ["99999-1"]
        assert tables["forms"].set_index("ID").open.to_dict() == {
            "1": True,
            "2": True,
            "3": False,
            "4": False,
            "5": False,
            "6": False,
        }

    def test_a_new_column_is_reported(self, capsys):
        """read_release prints a column in neither list, and does not read it.

        It does not print a known column.
        """
        file_bytes = loinc_zip({"ABCD_NEW": "abcd", "FORMULA": ""})
        tables = loinc.read_release(io.BytesIO(file_bytes))
        assert "ABCD_NEW" not in tables["codes"].columns
        printed = capsys.readouterr().out
        assert "new column in LoincTable/Loinc.csv: 'ABCD_NEW', not read" in printed
        assert "FORMULA" not in printed
        assert "ExtCodeDisplayName" not in printed

    def test_without_credentials_or_zip_the_instructions_are_given(
        self, monkeypatch, tmp_path
    ):
        """With no zip and no credentials, the error says how to get the release."""
        monkeypatch.delenv("LOINC_USERNAME", raising=False)
        manifest = {"sources": [{"name": loinc.RELEASE, "version": "9.99"}]}
        with pytest.raises(FileNotFoundError, match="LOINC_USERNAME"):
            loinc.fetch_source(tmp_path, manifest)

    def test_a_zip_with_another_md5_is_refused(self, tmp_path):
        """A zip placed by hand must have the MD5 that the manifest pins."""
        (tmp_path / "Loinc_9.99.zip").write_bytes(loinc_zip())
        manifest = {
            "sources": [{"name": loinc.RELEASE, "version": "9.99", "md5": "abcd"}]
        }
        with pytest.raises(ValueError, match="pins abcd. Delete it to download"):
            loinc.fetch_source(tmp_path, manifest)

    def test_a_download_with_another_md5_is_not_kept(self, monkeypatch, tmp_path):
        """fetch_source refuses a download without LOINC's published MD5, and does not keep it."""
        monkeypatch.setenv("LOINC_USERNAME", "abcd")
        monkeypatch.setenv("LOINC_PASSWORD", "efgh")
        monkeypatch.setattr(
            loinc,
            "fetch",
            lambda url, **request: json.dumps({"downloadMD5Hash": "abcd"}).encode(),
        )
        monkeypatch.setattr(
            loinc,
            "downloaded",
            served({loinc.DOWNLOAD.format(version="9.99"): loinc_zip()}),
        )
        manifest = {"sources": [{"name": loinc.RELEASE, "version": "9.99"}]}
        with pytest.raises(ValueError, match="MD5"):
            loinc.fetch_source(tmp_path, manifest)
        assert not (tmp_path / "Loinc_9.99.zip").exists()

    def test_a_download_with_another_md5_than_pinned_is_refused(
        self, monkeypatch, tmp_path
    ):
        """fetch_source refuses a download whose MD5 is not the MD5 that the manifest pins.

        The download has LOINC's published MD5, and fetch_source does not keep it.
        """
        file_bytes = loinc_zip()
        monkeypatch.setenv("LOINC_USERNAME", "abcd")
        monkeypatch.setenv("LOINC_PASSWORD", "efgh")
        published = {
            "downloadMD5Hash": hashlib.md5(
                file_bytes, usedforsecurity=False
            ).hexdigest()
        }
        monkeypatch.setattr(
            loinc, "fetch", lambda url, **request: json.dumps(published).encode()
        )
        monkeypatch.setattr(
            loinc,
            "downloaded",
            served({loinc.DOWNLOAD.format(version="9.99"): file_bytes}),
        )
        manifest = {
            "sources": [{"name": loinc.RELEASE, "version": "9.99", "md5": "abcd"}]
        }
        with pytest.raises(ValueError, match="the manifest's is abcd"):
            loinc.fetch_source(tmp_path, manifest)
        assert not (tmp_path / "Loinc_9.99.zip").exists()

    def test_a_zip_with_the_pinned_md5_is_read(self, tmp_path):
        """fetch_source reads a zip placed by hand with the pinned MD5, and records its MD5."""
        file_bytes = loinc_zip()
        (tmp_path / "Loinc_9.99.zip").write_bytes(file_bytes)
        md5 = hashlib.md5(file_bytes, usedforsecurity=False).hexdigest()
        manifest = {"sources": [{"name": loinc.RELEASE, "version": "9.99", "md5": md5}]}
        tables, found, counts = loinc.fetch_source(tmp_path, manifest)
        assert len(tables["codes"]) == 3
        # 99999-2 has its own notice, and 99999-5 sits only in a closed panel.
        assert counts == {"codes": 3, "not_open": 2}
        assert found[0]["md5"] == md5


class TestCdisc:
    """CDISC's terminology files."""

    def test_na_is_a_value_not_missing(self):
        """read_package keeps a submission value of NA as the text NA."""
        package_text = (
            "\t".join(cdisc.COLUMNS)
            + "\n"
            + "\t".join(
                [
                    "C999901",
                    "C999902",
                    "",
                    "Abcd",
                    "NA",
                    "",
                    "Not applicable",
                    "Not Applicable",
                ]
            )
        )
        frame = cdisc.read_package(package_text.encode(), "sdtm")
        assert frame["CDISC Submission Value"].tolist() == ["NA"]
        assert frame.package.tolist() == ["sdtm"]

    def test_quotes_are_text_and_a_lost_column_is_an_error(self):
        """read_package reads a leading quote as written, and raises on a missing column."""
        row = ["C999901", "C999902", "", "Abcd", '"Abcd', "", "Abcd", "Abcd"]
        package_text = "\t".join(cdisc.COLUMNS) + "\n" + "\t".join(row)
        frame = cdisc.read_package(package_text.encode(), "sdtm")
        assert frame["CDISC Submission Value"].tolist() == ['"Abcd']
        renamed = package_text.replace("CDISC Synonym(s)", "CDISC Synonyms")
        with pytest.raises(ValueError):
            cdisc.read_package(renamed.encode(), "sdtm")


def cde_element(
    tiny_id, copyright_status="Public domain, free to use", no_render_allowed=False
):
    """A fictional record of the NIH CDE export."""
    return {
        "tinyId": tiny_id,
        "stewardOrg": {"name": "Abcd"},
        "registrationState": {
            "registrationStatus": "Qualified",
            "administrativeStatus": "Published",
        },
        "copyrightStatus": copyright_status,
        "noRenderAllowed": no_render_allowed,
        "designations": [
            {"designation": "Abcd score", "tags": []},
            {"designation": "Abcd?", "tags": ["Preferred Question Text"]},
        ],
        "definitions": [{"definition": "The abcd score.", "tags": []}],
        "ids": [{"source": "BRICS Variable Name", "id": "AbcdScore"}],
        "valueDomain": {
            "datatype": "Value List",
            "permissibleValues": [{"permissibleValue": "1", "valueMeaningName": "Low"}],
        },
        "properties": [{"key": "Abcd", "value": "Efgh"}],
    }


class TestCde:
    """The NIH CDE export's tables, restriction fields and count check."""

    def test_tables_and_the_allow_list(self, capsys):
        """In read_export, only a public-domain element with noRenderAllowed false is open.

        read_export prints a new copyright status.
        """
        unmarked = cde_element("abcd4")
        del unmarked["noRenderAllowed"]
        tables = cde.read_export(
            [
                cde_element("abcd1"),
                cde_element("abcd2", no_render_allowed=True),
                cde_element("abcd3", copyright_status="Abcd copyright"),
                unmarked,
            ]
        )
        elements = tables["elements"].set_index("tiny_id")
        assert elements.open.to_dict() == {
            "abcd1": True,
            "abcd2": False,
            "abcd3": False,
            "abcd4": False,
        }
        assert elements.no_render_allowed.to_dict() == {
            "abcd1": "false",
            "abcd2": "true",
            "abcd3": "false",
            "abcd4": "",
        }
        assert "Abcd copyright" in capsys.readouterr().out
        designations = tables["designations"]
        assert designations[designations.tiny_id == "abcd1"].tags.tolist() == [
            "",
            "Preferred Question Text",
        ]
        assert tables["values"].value_meaning_name.unique().tolist() == ["Low"]
        assert tables["ids"].id.unique().tolist() == ["AbcdScore"]

    def test_retired_elements_are_asked_for(self, monkeypatch, tmp_path):
        """The export's query and the search's query both ask for retired elements."""
        (tmp_path / "SearchExport.json").write_text("[]")
        export = MagicMock(return_value=[cde_element("abcd1")])
        monkeypatch.setattr(cde, "export", export)
        cde.fetch_source(tmp_path, {"sources": []})
        _, _, query = export.call_args.args
        assert query["includeRetired"] is True
        search = MagicMock(return_value=b'{"totalItems": 1}')
        monkeypatch.setattr(cde, "fetch", search)
        assert cde.search_total() == 1
        assert search.call_args.kwargs["json"]["includeRetired"] is True

    def test_an_export_short_of_the_total_is_not_kept(self, monkeypatch, tmp_path):
        """cde.export raises on a count other than the search's total, and keeps nothing."""
        monkeypatch.setattr(cde, "search_total", lambda: 2)
        monkeypatch.setattr(
            download,
            "fetch",
            lambda url, **request: json.dumps([cde_element("abcd1")]).encode(),
        )
        with pytest.raises(ValueError, match="search reports"):
            cde.export(tmp_path / "SearchExport.json", "https://example.org/export", {})
        assert list(tmp_path.iterdir()) == []


def cadsr_element(public_id, version, documents=(), long_name="Abcd Score"):
    """A fictional caDSR DataElement record."""
    docs = "".join(
        f"<REFERENCEDOCUMENTSLIST_ITEM><Name>{kind}</Name><DocumentType>{kind}</DocumentType>"
        f"<DocumentText>{text}</DocumentText></REFERENCEDOCUMENTSLIST_ITEM>"
        for kind, text in documents
    )
    return f"""<DataElement num="1">
  <PUBLICID>{public_id}</PUBLICID><VERSION>{version}</VERSION>
  <LONGNAME>{long_name}</LONGNAME><PREFERREDNAME>ABCD_SCR</PREFERREDNAME>
  <PREFERREDDEFINITION>The abcd score.</PREFERREDDEFINITION>
  <WORKFLOWSTATUS>RELEASED</WORKFLOWSTATUS><REGISTRATIONSTATUS>Qualified</REGISTRATIONSTATUS>
  <CONTEXTNAME>ABCD</CONTEXTNAME>
  <VALUEDOMAIN><Datatype>CHARACTER</Datatype><ValueDomainType>Enumerated</ValueDomainType>
    <PermissibleValues><PermissibleValues_ITEM><VALIDVALUE>1</VALIDVALUE><VALUEMEANING>Low</VALUEMEANING><PVBEGINDATE>2002-02-11</PVBEGINDATE><PVENDDATE>2020-01-01</PVENDDATE></PermissibleValues_ITEM></PermissibleValues>
  </VALUEDOMAIN>
  <ALTERNATENAMELIST><ALTERNATENAMELIST_ITEM><ContextName>ABCD</ContextName><AlternateName>abcd</AlternateName><AlternateNameType>ABCD Alt Name</AlternateNameType><Language>ENGLISH</Language></ALTERNATENAMELIST_ITEM></ALTERNATENAMELIST>
  <REFERENCEDOCUMENTSLIST>{docs}</REFERENCEDOCUMENTSLIST>
</DataElement>"""


class TestCadsr:
    """caDSR's snapshot: latest versions, and its restriction field."""

    def test_latest_version_once_and_the_use_field(self, capsys):
        """read_snapshot keeps each element once, at its latest version.

        A proprietary document, or a document of a new type, closes its element.
        """
        xml = (
            "<DataElementsList>"
            + "".join(
                [
                    cadsr_element("9999901", "1", long_name="Old Abcd Score"),
                    cadsr_element(
                        "9999901", "2", [("Preferred Question Text", "Abcd?")]
                    ),
                    cadsr_element(
                        "9999901", "2", [("Preferred Question Text", "Abcd?")]
                    ),
                    cadsr_element("9999902", "1", [(cadsr.PROPRIETARY, "Ask Abcd.")]),
                    cadsr_element("9999903", "1", [("Abcd Note", "efgh")]),
                ]
            )
            + "</DataElementsList>"
        )
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as bundle:
            bundle.writestr("cde_xml_1.xml", xml)
        tables = cadsr.read_snapshot(buffer)
        elements = tables["elements"].set_index("public_id")
        assert elements.loc["9999901", "long_name"] == "Abcd Score"
        assert len(elements) == 3
        assert elements.open.to_dict() == {
            "9999901": True,
            "9999902": False,
            "9999903": False,
        }
        assert "Abcd Note" in capsys.readouterr().out
        documents = tables["documents"]
        assert documents[documents.public_id == "9999901"].text.tolist() == ["Abcd?"]
        assert tables["values"].meaning.unique().tolist() == ["Low"]
        assert tables["values"].end_date.unique().tolist() == ["2020-01-01"]

    def test_a_fetch_counts_every_closed_element_as_not_open(self, tmp_path, capsys):
        """fetch_source counts an element with a proprietary or a new document type as not open."""
        xml = (
            "<DataElementsList>"
            + cadsr_element("9999901", "1")
            + cadsr_element("9999902", "1", [(cadsr.PROPRIETARY, "Ask Abcd.")])
            + cadsr_element("9999903", "1", [("Abcd Note", "efgh")])
            + "</DataElementsList>"
        )
        day = "2099-01-01"
        with zipfile.ZipFile(tmp_path / f"releasedCDEsXML-OD.zip.{day}", "w") as bundle:
            bundle.writestr("cde_xml_1.xml", xml)
        cadsr.fetch_source(
            tmp_path, {"sources": [{"name": cadsr.SNAPSHOT, "version": day}]}
        )
        assert "3 elements: 1 open, 2 not open" in capsys.readouterr().out

    def test_versions_compare_as_decimal_numbers(self):
        """Version 2.4 is later than 2.31, as caDSR stores versions as numbers."""
        xml = (
            "<DataElementsList>"
            + cadsr_element("9999901", "2.31", [("Abcd Note", "a")], "Abcd Older")
            + cadsr_element("9999901", "2.4", [("Abcd Note", "b")], "Abcd Newer")
            + "</DataElementsList>"
        )
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as bundle:
            bundle.writestr("cde_xml_1.xml", xml)
        elements = cadsr.read_snapshot(buffer)["elements"]
        assert elements.long_name.tolist() == ["Abcd Newer"]

    def test_a_version_not_a_number_names_its_element(self):
        """cadsr.version names the element in its error, when the version is not a number."""
        with pytest.raises(ValueError, match="9999901"):
            cadsr.version({"public_id": "9999901", "version": "abcd"})


VARIABLE_LIST = b"""<html><body><table>
<tr><th>Variable Name</th><th>Variable Description</th><th>Data File Name</th>
<th>Data File Description</th><th>Begin Year</th><th>EndYear</th><th>Component</th>
<th>Use Constraints</th></tr>
<tr><td>ABCDXYZ</td><td>Abcd score</td><td>ABCD_J</td><td>Abcd</td><td>2017</td>
<td>2018</td><td>Questionnaire</td><td>None</td></tr>
</table></body></html>"""

CODEBOOK = b"""<html><body>
<div class="pagebreak"><h3 class="vartitle" id="ABCDXYZ">ABCDXYZ - Abcd score</h3>
<dl><dt>Variable Name: </dt><dd>ABCDXYZ</dd><dt>SAS Label: </dt><dd>Abcd score</dd>
<dt>English Text: </dt><dd>How abcd are you?</dd><dt>Target: </dt><dd> Both males and
 females 18 YEARS - 150 YEARS</dd><dt>Target: </dt><dd>Females only 16 YEARS - 49 YEARS</dd>
<dt>English Instructions: </dt><dd>Read the abcd card.</dd></dl>
<table class="values"><thead><tr><th>Code or Value</th><th>Value Description</th></tr></thead>
<tbody><tr><td>1</td><td>Very</td></tr><tr><td>2 to 9</td><td>Range of Values</td></tr>
<tr><td>.</td><td>Missing</td></tr></tbody></table></div>
</body></html>"""


class TestNhanes:
    """NHANES' variable lists and codebook pages."""

    def test_variable_list(self):
        """read_variable_list reads the variable list's columns under their short names."""
        frame = nhanes.read_variable_list(VARIABLE_LIST)
        assert frame.to_dict("records") == [
            {
                "name": "ABCDXYZ",
                "description": "Abcd score",
                "data_file": "ABCD_J",
                "data_file_description": "Abcd",
                "begin_year": "2017",
                "end_year": "2018",
                "component": "Questionnaire",
                "use_constraints": "None",
            }
        ]

    def test_a_list_without_a_column_is_an_error(self):
        """read_variable_list refuses a variable list that lost a column.

        It does not read the list with the column empty.
        """
        with pytest.raises(ValueError, match="Begin Year"):
            nhanes.read_variable_list(VARIABLE_LIST.replace(b"Begin Year", b"Start"))

    def test_codebook_keeps_every_value_row(self):
        """read_codebook reads the texts, every target and every row of the value table."""
        variables, values = nhanes.read_codebook(CODEBOOK)
        assert variables == [
            {
                "name": "ABCDXYZ",
                "sas_label": "Abcd score",
                "english_text": "How abcd are you?",
                "english_instructions": "Read the abcd card.",
                "target": "Both males and females 18 YEARS - 150 YEARS|"
                "Females only 16 YEARS - 49 YEARS",
                "hard_edits": "",
            }
        ]
        assert [(v["code"], v["label"]) for v in values] == [
            ("1", "Very"),
            ("2 to 9", "Range of Values"),
            (".", "Missing"),
        ]

    def test_a_codebook_row_takes_open_from_its_data_file(self):
        """add_open gives each codebook row its data file's open, though the lists lack its variable."""
        variables = pd.DataFrame(
            {
                "cycle": ["2017", "2017"],
                "data_file": ["ABCD_J", "EFGH_J"],
                "open": [True, False],
            }
        )
        codebook = pd.DataFrame(
            {
                "cycle": ["2017", "2017"],
                "data_file": ["ABCD_J", "EFGH_J"],
                "name": ["ABCDBOX", "EFGHXYZ"],
            }
        )
        assert nhanes.add_open(codebook, variables).open.tolist() == [True, False]

    def test_cycles_start_on_odd_years(self):
        """cycle puts a file that begins in 2000 in the 1999 cycle."""
        assert nhanes.cycle("2000") == 1999
        assert nhanes.cycle("2017") == 2017

    @pytest.fixture
    def pages(self, monkeypatch):
        """A variable list of two data files, one with a new Use Constraints value."""
        monkeypatch.setattr(nhanes, "COMPONENTS", ["Questionnaire"])
        second = (
            b"<tr><td>EFGHXYZ</td><td>Efgh score</td><td>EFGH_J</td><td>Efgh</td>"
            b"<td>2017</td><td>2018</td><td>Questionnaire</td><td>Abcd Only</td></tr>"
        )
        listing = VARIABLE_LIST.replace(b"</table>", second + b"</table>")
        return {
            nhanes.VARIABLE_LIST.format(component="Questionnaire"): listing,
            nhanes.CODEBOOK.format(cycle=2017, data_file="ABCD_J"): CODEBOOK,
        }

    def test_a_codebook_not_found_is_left_out(
        self, pages, monkeypatch, capsys, tmp_path
    ):
        """fetch_source counts a data file whose codebook page is not found, and reads the rest."""
        pages[nhanes.CODEBOOK.format(cycle=2017, data_file="EFGH_J")] = http_error(404)
        monkeypatch.setattr(nhanes, "downloaded", served(pages))
        tables, found, counts = nhanes.fetch_source(tmp_path, {"sources": []})
        assert counts["data_files_without_codebook"] == 1
        printed = capsys.readouterr().out
        assert "new value of Use Constraints: 'Abcd Only' on 1 items" in printed
        assert "2 variables: 1 open, 1 not open" in printed
        assert "2 data files: 1 without a public codebook" in printed
        assert tables["variables"].set_index("name").open.to_dict() == {
            "ABCDXYZ": True,
            "EFGHXYZ": False,
        }
        assert tables["codebook"].data_file.tolist() == ["ABCD_J"]
        assert tables["variables"].cycle.unique().tolist() == ["2017"]
        assert tables["codebook"].open.tolist() == [True]
        assert len(tables["values"]) == 3
        assert [source["name"] for source in found] == [
            "NHANES variable list, Questionnaire",
            "NHANES codebooks",
        ]

    def test_an_odd_data_file_name_stops_the_fetch(self, pages, monkeypatch, tmp_path):
        """fetch_source refuses a data file name with characters outside letters, digits and _."""
        listing = pages[nhanes.VARIABLE_LIST.format(component="Questionnaire")]
        pages[nhanes.VARIABLE_LIST.format(component="Questionnaire")] = listing.replace(
            b"EFGH_J", b"../EFGH_J"
        )
        monkeypatch.setattr(nhanes, "downloaded", served(pages))
        with pytest.raises(ValueError, match="odd data files"):
            nhanes.fetch_source(tmp_path, {"sources": []})
        assert not (tmp_path / "EFGH_J.htm").exists()

    def test_a_page_not_found_is_not_asked_for_again(
        self, pages, monkeypatch, capsys, tmp_path
    ):
        """A later fetch reads the list of pages not found, and needs no network."""
        pages[nhanes.CODEBOOK.format(cycle=2017, data_file="EFGH_J")] = http_error(404)
        monkeypatch.setattr(nhanes, "downloaded", served(pages))
        nhanes.fetch_source(tmp_path, {"sources": []})
        assert (
            tmp_path / "codebooks" / nhanes.NOT_FOUND
        ).read_text() == "2017/EFGH_J\n"
        monkeypatch.setattr(nhanes, "downloaded", served({}))
        tables, _, _ = nhanes.fetch_source(tmp_path, {"sources": []})
        assert "2 data files: 1 without a public codebook" in capsys.readouterr().out
        assert tables["codebook"].data_file.tolist() == ["ABCD_J"]

    def test_another_page_than_a_codebook_is_not_kept(
        self, pages, monkeypatch, tmp_path
    ):
        """A page served with success but without a codebook stops the fetch, and is not kept."""
        failed = nhanes.CODEBOOK.format(cycle=2017, data_file="EFGH_J")
        pages[failed] = b"<html><body>Checking your browser...</body></html>"
        monkeypatch.setattr(nhanes, "downloaded", served(pages))
        with pytest.raises(RuntimeError, match="unexpected page"):
            nhanes.fetch_source(tmp_path, {"sources": []})
        assert not (tmp_path / "codebooks" / "2017" / "EFGH_J.htm").exists()

    def test_another_download_failure_stops_the_fetch(
        self, pages, monkeypatch, tmp_path
    ):
        """A codebook page that fails for another reason stops the fetch, and the error names it."""
        failed = nhanes.CODEBOOK.format(cycle=2017, data_file="EFGH_J")
        pages[failed] = requests.ConnectionError("connection reset")
        monkeypatch.setattr(nhanes, "downloaded", served(pages))
        with pytest.raises(RuntimeError, match="EFGH_J"):
            nhanes.fetch_source(tmp_path, {"sources": []})

    def test_a_failed_page_stops_the_fetch_at_once(self, pages, monkeypatch, tmp_path):
        """The fetch stops at the first page that fails, and asks for no page after it."""
        first = nhanes.CODEBOOK.format(cycle=2017, data_file="ABCD_J")
        later_url = nhanes.CODEBOOK.format(cycle=2017, data_file="EFGH_J")
        pages[first] = requests.ConnectionError("connection reset")
        pages[later_url] = CODEBOOK
        asked, serve = [], served(pages)

        def downloaded(url, path, **request):
            """Serve the page, and note that it was asked for."""
            asked.append(url)
            return serve(url, path, **request)

        monkeypatch.setattr(nhanes, "downloaded", downloaded)
        with pytest.raises(RuntimeError, match="ABCD_J"):
            nhanes.fetch_source(tmp_path, {"sources": []})
        assert later_url not in asked

    def test_pages_not_found_before_a_failure_are_kept(
        self, pages, monkeypatch, tmp_path
    ):
        """A fetch that stops still lists the pages that it found missing."""
        pages[nhanes.CODEBOOK.format(cycle=2017, data_file="ABCD_J")] = http_error(404)
        failed = nhanes.CODEBOOK.format(cycle=2017, data_file="EFGH_J")
        pages[failed] = requests.ConnectionError("connection reset")
        monkeypatch.setattr(nhanes, "downloaded", served(pages))
        with pytest.raises(RuntimeError, match="EFGH_J"):
            nhanes.fetch_source(tmp_path, {"sources": []})
        listed = tmp_path / "codebooks" / nhanes.NOT_FOUND
        assert listed.read_text().split() == ["2017/ABCD_J"]


DUMP = """CREATE TABLE `protocols` (
  `id` int NOT NULL,
  `code` varchar(9),
  `name` varchar(9),
  `description` text,
  `visible` tinyint,
  `release_date` datetime,
  `version` int,
  `status` varchar(9),
  PRIMARY KEY (`id`)
) ENGINE=InnoDB;
INSERT INTO `protocols` VALUES (1,'abcd','Abcd','It''s abcd',1,NULL,1,'new'),(2,'efgh','Efgh','Efgh\\'s',0,NULL,1,'new');
CREATE TABLE `protocol_availability_types` (
  `id` int NOT NULL,
  `name` varchar(30),
  `definition` text
);
INSERT INTO `protocol_availability_types` VALUES (1,'Available','Free'),(2,'Limited Availability','Ask');
CREATE TABLE `protocols_protocol_availability_types` (
  `id` int NOT NULL,
  `protocol_id` int,
  `protocol_availability_type_id` int
);
INSERT INTO `protocols_protocol_availability_types` VALUES (1,1,1),(2,2,2);
CREATE TABLE `variables` (
  `id` int NOT NULL,
  `name` varchar(30),
  `code` varchar(30),
  `description` text,
  `protocol_id` int,
  `type` varchar(9),
  `units` varchar(9),
  `min` varchar(9),
  `max` varchar(9),
  `comment1` text,
  `comment2` text,
  `variable_values` text,
  `version_num` int,
  `created_dt` datetime
);
INSERT INTO `variables` VALUES (2,'PX1_Abcd','PX1','Abcd?',1,'string','','','','','','Yes|No',0,NULL),(10,'PX2_Efgh','PX2','Efgh?',2,'string','','','','','','',0,NULL),(3,'PX9_Covid','PX9','Covid?',99,'string','','','','','','',0,NULL);
CREATE TABLE `variable_gap_mappings` (
  `id` int NOT NULL,
  `variable_id` int,
  `gap_study_name` varchar(30),
  `gap_study_accession` varchar(9),
  `gap_phv` varchar(12),
  `gap_variable_name` varchar(30),
  `gap_variable_desc` text,
  `created_dt` datetime,
  `map_level` varchar(12),
  `variable_name` varchar(30)
);
INSERT INTO `variable_gap_mappings` VALUES (1,2,'Abcd Study','phs999999','phv99999901','ABCD','abcd answer',NULL,'comparable','PX1_Abcd');
CREATE TABLE `protocols_old_protocols_new` (
  `id` int NOT NULL,
  `protocol_old_id` int,
  `protocol_new_id` int
);
INSERT INTO `protocols_old_protocols_new` VALUES (1,2,1);
CREATE TABLE `releases` (
  `id` int NOT NULL,
  `name` varchar(20),
  `release_date` datetime
);
INSERT INTO `releases` VALUES (1,'Ver 9.0','2026-01-01 00:00:00'),(2,'Ver 9.1','2026-02-01 00:00:00');
"""


def phenx_zip():
    """A fictional PhenX export: a zip holding phenx.sql."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        bundle.writestr("phenx.sql", DUMP)
    return buffer.getvalue()


class TestPhenx:
    """PhenX's database export: its dump, tables and release."""

    def test_insert_rows_with_quotes_escapes_and_null(self):
        """insert_rows reads values as MySQL writes them.

        The values hold doubled and escaped quotes, a NULL and a bare number.
        """
        assert phenx.insert_rows("(1,'It''s','a\\'b\\nc',NULL);") == [
            ["1", "It's", "a'b\nc", None]
        ]

    def test_a_row_short_of_its_columns_is_an_error(self):
        """read_dump refuses a row with fewer values than its table's columns.

        It does not pad the row.
        """
        dump = DUMP.replace("(1,'Available','Free')", "(1,'Available')")
        with pytest.raises(ValueError, match="protocol_availability_types"):
            phenx.read_dump(io.BytesIO(dump.encode()), phenx.TABLES)

    def test_the_latest_release_is_by_date_then_id(self):
        """Two releases on one day: the later id is the latest."""
        dump = DUMP.replace(
            "(2,'Ver 9.1','2026-02-01 00:00:00')",
            "(2,'Ver 9.1','2026-02-01 00:00:00'),(3,'Ver 9.2','2026-02-01 00:00:00')",
        )
        tables = phenx.read_export(
            phenx.read_dump(io.BytesIO(dump.encode()), phenx.TABLES)
        )
        assert tables["release"].name.tolist() == ["Ver 9.2"]

    def test_export_tables_availability_and_release(self, capsys):
        """A variable is open when its protocol is Available.

        A variable of an unlisted protocol is not open, and read_export prints the count.
        """
        dump = phenx.read_dump(io.BytesIO(DUMP.encode()), phenx.TABLES)
        tables = phenx.read_export(dump)
        assert (
            "1 variables are not open: their 1 protocols are missing from the"
            " export's protocol table" in capsys.readouterr().out
        )
        variables = tables["variables"].set_index("name")
        assert variables.open.to_dict() == {
            "PX1_Abcd": True,
            "PX9_Covid": False,
            "PX2_Efgh": False,
        }
        assert variables.loc["PX2_Efgh", "protocol_visible"] == "0"
        assert variables.loc["PX9_Covid", "availability"] == ""
        assert tables["variables"].id.tolist() == ["2", "3", "10"]
        assert tables["protocols"].description.tolist() == ["It's abcd", "Efgh's"]
        assert tables["protocols"].open.tolist() == [True, False]
        assert tables["mappings"].gap_phv.tolist() == ["phv99999901"]
        assert tables["release"].name.tolist() == ["Ver 9.1"]

    def test_an_export_is_downloaded_once_and_read(self, monkeypatch, tmp_path):
        """fetch_source downloads the export from PhenX's address, and keeps it.

        It reads the export's tables, and records its release.
        """
        monkeypatch.setattr(
            phenx, "downloaded", served({phenx.EXPORT_URL: phenx_zip()})
        )
        manifest = {"sources": [{"name": phenx.EXPORT, "version": "Ver 9.1"}]}
        tables, found, counts = phenx.fetch_source(tmp_path, manifest)
        assert counts["variables"] == len(tables["variables"]) == 3
        assert (tmp_path / "Phenx_DB.zip").exists()
        assert tables["replacements"].protocol_new_id.tolist() == ["1"]
        assert found[0]["role"] == "service"
        assert found[0]["version"] == "Ver 9.1"

    def test_a_download_without_the_dump_is_not_kept(self, monkeypatch, tmp_path):
        """fetch_source raises on a download that is not a zip with phenx.sql, and keeps nothing."""
        monkeypatch.setattr(
            phenx, "downloaded", served({phenx.EXPORT_URL: b"not a zip"})
        )
        manifest = {"sources": [{"name": phenx.EXPORT}]}
        with pytest.raises(ValueError, match="cannot be read as a zip"):
            phenx.fetch_source(tmp_path, manifest)
        assert list(tmp_path.iterdir()) == []

    def test_another_release_than_pinned_is_refused(self, tmp_path):
        """fetch_source refuses an export of a release that the manifest does not pin."""
        (tmp_path / "Phenx_DB.zip").write_bytes(phenx_zip())
        manifest = {"sources": [{"name": phenx.EXPORT, "version": "Ver 8.0"}]}
        with pytest.raises(
            ValueError, match="is PhenX Ver 9.1, but the manifest pins Ver 8.0"
        ) as raised:
            phenx.fetch_source(tmp_path, manifest)
        assert "follow 'Newer releases'" in str(raised.value)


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


STUDIES_FOLDER = "/dbgap/studies"
MAINTENANCE_PAGE = (
    b"<html><head><title>Scheduled maintenance</title></head>"
    b"<body>The service is down for maintenance.</body></html>"
)
DBGAP_RELEASE = "phs999999.v2.p1"
DBGAP_RELEASE_URL = dbgap_folders.release_url(DBGAP_RELEASE)
DBGAP_DICTIONARY_FILE = "phs999999.v2.pht999999.v1.Baseline.data_dict.xml"
DBGAP_REPORT_FILE = "phs999999.v2.pht999999.v1.p1.Baseline.var_report.xml"
DBGAP_DICTIONARY = b"""<?xml version="1.0"?>
<data_table id="pht999999.v1" study_id="phs999999.v2" participant_set="1">
<variable id="phv99999901.v1"><name>BMI</name>
<description>Body mass index at baseline</description>
<type>decimal</type><unit>kg/m2</unit></variable>
<variable id="phv99999902.v1"><name>CURSMK</name>
<description>Current cigarette smoker</description><type>encoded value</type>
<value code="1">Yes</value><value code="2">No</value></variable>
<variable id="phv99999903.v1"><name>AGE</name>
<description>Age at baseline, in years</description><type>string</type></variable>
</data_table>"""
DBGAP_REPORT = b"""<?xml version="1.0"?>
<data_table name="Baseline" dataset_id="pht999999.v1" study_id="phs999999.v2">
<variable id="phv99999901.v1.p1" var_name="BMI" calculated_type="decimal"/>
<variable id="phv99999902.v1.p1" var_name="CURSMK" calculated_type="enum_integer"/>
<variable id="phv99999903.v1.p1" var_name="AGE" calculated_type="integer"/>
</data_table>"""


class TestDbgap:
    """dbGaP's data dictionaries and variable reports, from its study folders."""

    def test_a_table_gives_its_variables_and_their_values(self, tmp_path):
        """read_table keeps each variable with the report's type, and each coded value's label, in order.

        AGE is declared ``string``, but the report calculates ``integer`` from
        the data, so its type is ``integer``. The types are in
        ``ai_harmonization.dbgap``'s words: ``decimal`` is ``float``, and a
        coded variable is ``string/encoded``. A table and a variable are their
        accessions without their versions. Yes comes before No, as the
        dictionary lists them, not in the order of their labels.
        """
        dictionary = tmp_path / DBGAP_DICTIONARY_FILE
        report = tmp_path / DBGAP_REPORT_FILE
        dictionary.write_bytes(DBGAP_DICTIONARY)
        report.write_bytes(DBGAP_REPORT)
        variables, values = dbgap.read_table(dictionary, report, "phs999999")
        row_key = {"study": "phs999999", "table": "pht999999"}
        assert variables == [
            {
                **row_key,
                "variable": "phv99999901",
                "name": "BMI",
                "description": "Body mass index at baseline",
                "type": "float",
            },
            {
                **row_key,
                "variable": "phv99999902",
                "name": "CURSMK",
                "description": "Current cigarette smoker",
                "type": "string/encoded",
            },
            {
                **row_key,
                "variable": "phv99999903",
                "name": "AGE",
                "description": "Age at baseline, in years",
                "type": "integer",
            },
        ]
        assert values == [
            {**row_key, "variable": "phv99999902", "position": 0, "label": "Yes"},
            {**row_key, "variable": "phv99999902", "position": 1, "label": "No"},
        ]

    @pytest.fixture
    def pages(self):
        """dbGaP's pages: two studies, one without phenotype tables.

        phs999998's release has no ``pheno_variable_summaries/`` folder, so
        its page is not found. phs999999 has two releases. Its older one, v1,
        holds the same table, for a fetch that pins v1.
        """
        older_release_url = dbgap_folders.release_url("phs999999.v1.p1")
        return {
            dbgap_folders.STUDIES: folder_page(
                STUDIES_FOLDER, ["phs999998/", "phs999999/"]
            ),
            f"{dbgap_folders.STUDIES}phs999998/": folder_page(
                f"{STUDIES_FOLDER}/phs999998", ["phs999998.v1.p1/"]
            ),
            dbgap_folders.release_url("phs999998.v1.p1"): http_error(404),
            f"{dbgap_folders.STUDIES}phs999999/": folder_page(
                f"{STUDIES_FOLDER}/phs999999", ["phs999999.v1.p1/", "phs999999.v2.p1/"]
            ),
            DBGAP_RELEASE_URL: folder_page(
                f"{STUDIES_FOLDER}/phs999999/{DBGAP_RELEASE}/pheno_variable_summaries",
                [DBGAP_DICTIONARY_FILE, DBGAP_REPORT_FILE, "datadict_v2.xsl"],
            ),
            DBGAP_RELEASE_URL + DBGAP_DICTIONARY_FILE: DBGAP_DICTIONARY,
            DBGAP_RELEASE_URL + DBGAP_REPORT_FILE: DBGAP_REPORT,
            older_release_url: folder_page(
                f"{STUDIES_FOLDER}/phs999999/phs999999.v1.p1/pheno_variable_summaries",
                ["phs999999.v1.pht999999.v1.Baseline.data_dict.xml"],
            ),
            older_release_url
            + "phs999999.v1.pht999999.v1.Baseline.data_dict.xml": DBGAP_DICTIONARY.replace(
                b'study_id="phs999999.v2"', b'study_id="phs999999.v1"'
            ),
        }

    @pytest.fixture(autouse=True)
    def waits(self, monkeypatch):
        """page's waits, one before each request, counted; they take no time."""
        waits = []
        monkeypatch.setattr(dbgap_folders.time, "sleep", waits.append)
        monkeypatch.setattr(dbgap_folders, "_next_request_time", 0.0)
        return waits

    def test_without_pins_the_fetch_reads_each_studys_latest_release(
        self, pages, waits, monkeypatch, tmp_path
    ):
        """With no release in the manifest, fetch_source reads each study's latest release, and pins it.

        The counts: 1 release with tables, 1 table with 3 variables. Each of
        the 7 pages waits for its turn in page: the study list, 2 study pages, 2
        release pages (one not found), the dictionary and the report. The
        older release, v1, is not read. The manifest's sources pin the one
        release that gave a table.
        """
        monkeypatch.setattr(dbgap_folders, "downloaded", served(pages))
        tables, found, counts = dbgap.fetch_source(tmp_path, {"sources": []})
        assert counts == {
            "releases": 1,
            "tables": 1,
            "unread_dictionaries": 0,
            "variables": 3,
        }
        assert tables["variables"].name.tolist() == ["BMI", "CURSMK", "AGE"]
        assert tables["variables"].open.tolist() == [True, True, True]
        assert tables["values"].label.tolist() == ["Yes", "No"]
        assert len(waits) == 7
        assert not (tmp_path / "phs999999.v1.p1").exists()
        assert [
            (
                source_entry["role"],
                source_entry["name"],
                source_entry["version"],
                source_entry["license"],
            )
            for source_entry in found
        ] == [
            (
                dbgap.RELEASE,
                "dbGaP variable summaries, phs999999",
                DBGAP_RELEASE,
                dbgap.LICENSE,
            )
        ]

    def test_a_pinned_release_is_read_without_the_study_list(
        self, pages, waits, monkeypatch, tmp_path
    ):
        """A manifest that pins v1 makes the fetch read v1, though v2 is newer, and read no study list.

        The 2 requests are v1's release page and its dictionary. v1 has no
        report, so its types are the declared ones: BMI is ``float``, and
        AGE, declared ``string``, stays ``string``.
        """
        monkeypatch.setattr(dbgap_folders, "downloaded", served(pages))
        pin = {"role": dbgap.RELEASE, "version": "phs999999.v1.p1"}
        tables, found, _ = dbgap.fetch_source(tmp_path, {"sources": [pin]})
        assert len(waits) == 2
        assert not (tmp_path / "studies").exists()
        assert tables["variables"].type.tolist() == [
            "float",
            "string/encoded",
            "string",
        ]
        assert [source_entry["version"] for source_entry in found] == [
            "phs999999.v1.p1"
        ]

    def test_a_pinned_release_that_gives_no_table_stops_the_fetch(
        self, pages, monkeypatch, tmp_path
    ):
        """A pinned release whose page is not found stops the fetch and names the release, so its pin is not lost.

        Without pins, the same 404 only means that the release has no
        tables, as for phs999998.
        """
        monkeypatch.setattr(dbgap_folders, "downloaded", served(pages))
        pins = [
            {"role": dbgap.RELEASE, "version": DBGAP_RELEASE},
            {"role": dbgap.RELEASE, "version": "phs999998.v1.p1"},
        ]
        with pytest.raises(
            RuntimeError,
            match=re.escape("pinned releases give no table: phs999998.v1.p1."),
        ):
            dbgap.fetch_source(tmp_path, {"sources": pins})

    def test_without_pins_a_later_fetch_finds_a_newer_release(
        self, pages, monkeypatch, tmp_path
    ):
        """With the kept study pages moved aside, a second fetch without pins finds and pins a release published since.

        Between the two fetches, phs999999 publishes v3, with the same table.
        """
        monkeypatch.setattr(dbgap_folders, "downloaded", served(pages))
        dbgap.fetch_source(tmp_path, {"sources": []})
        (tmp_path / "studies").rename(tmp_path / "studies.old")
        newer_release_url = dbgap_folders.release_url("phs999999.v3.p1")
        pages[f"{dbgap_folders.STUDIES}phs999999/"] = folder_page(
            f"{STUDIES_FOLDER}/phs999999",
            ["phs999999.v1.p1/", "phs999999.v2.p1/", "phs999999.v3.p1/"],
        )
        pages[newer_release_url] = folder_page(
            f"{STUDIES_FOLDER}/phs999999/phs999999.v3.p1/pheno_variable_summaries",
            ["phs999999.v3.pht999999.v1.Baseline.data_dict.xml"],
        )
        pages[
            newer_release_url + "phs999999.v3.pht999999.v1.Baseline.data_dict.xml"
        ] = DBGAP_DICTIONARY.replace(
            b'study_id="phs999999.v2"', b'study_id="phs999999.v3"'
        )
        monkeypatch.setattr(dbgap_folders, "downloaded", served(pages))
        _, found, _ = dbgap.fetch_source(tmp_path, {"sources": []})
        assert [source_entry["version"] for source_entry in found] == [
            "phs999999.v3.p1"
        ]

    def test_a_dictionary_that_is_not_well_formed_leaves_out_its_table(
        self, pages, monkeypatch, tmp_path, capsys
    ):
        """A whole dictionary with a byte that is not UTF-8, as dbGaP serves a few, is kept; its table is left out and counted, and its release stays pinned.

        The unit ``kg/m\xb2`` is written with Latin-1's superscript two.
        """
        pages[DBGAP_RELEASE_URL + DBGAP_DICTIONARY_FILE] = DBGAP_DICTIONARY.replace(
            b"kg/m2", b"kg/m\xb2"
        )
        monkeypatch.setattr(dbgap_folders, "downloaded", served(pages))
        tables, found, counts = dbgap.fetch_source(tmp_path, {"sources": []})
        assert (counts["tables"], counts["unread_dictionaries"]) == (1, 1)
        assert tables["variables"].empty
        assert DBGAP_DICTIONARY_FILE in capsys.readouterr().out
        assert (tmp_path / DBGAP_RELEASE / DBGAP_DICTIONARY_FILE).exists()
        assert [source_entry["version"] for source_entry in found] == [DBGAP_RELEASE]

    def test_a_later_fetch_makes_no_request(self, pages, waits, monkeypatch, tmp_path):
        """A second fetch, with the releases that the first one pinned, reads the kept pages without a request."""
        monkeypatch.setattr(dbgap_folders, "downloaded", served(pages))
        first_tables, first_found, first_counts = dbgap.fetch_source(
            tmp_path, {"sources": []}
        )
        waits.clear()
        monkeypatch.setattr(dbgap_folders, "downloaded", served({}))
        tables, found, counts = dbgap.fetch_source(tmp_path, {"sources": first_found})
        assert tables["variables"].equals(first_tables["variables"])
        assert (found, counts) == (first_found, first_counts)
        assert waits == []

    @pytest.mark.parametrize(
        "study_page",
        [http_error(404), folder_page(f"{STUDIES_FOLDER}/phs999997", ["analyses/"])],
    )
    def test_a_study_without_a_release_gives_nothing(
        self, study_page, pages, monkeypatch, tmp_path
    ):
        """A study whose page is not found, or lists no release, gives no release and no error."""
        pages[dbgap_folders.STUDIES] = folder_page(
            STUDIES_FOLDER, ["phs999997/", "phs999998/", "phs999999/"]
        )
        pages[f"{dbgap_folders.STUDIES}phs999997/"] = study_page
        monkeypatch.setattr(dbgap_folders, "downloaded", served(pages))
        _, found, _ = dbgap.fetch_source(tmp_path, {"sources": []})
        assert [source_entry["version"] for source_entry in found] == [DBGAP_RELEASE]

    @pytest.mark.parametrize(
        "failed_page",
        [
            f"{dbgap_folders.STUDIES}phs999999/",
            DBGAP_RELEASE_URL,
            DBGAP_RELEASE_URL + DBGAP_DICTIONARY_FILE,
        ],
    )
    def test_a_failed_download_stops_the_fetch(
        self, failed_page, pages, monkeypatch, tmp_path
    ):
        """A study page, a release page or a dictionary that fails to download, here with 500, stops the fetch and names the fix."""
        pages[failed_page] = http_error(500)
        monkeypatch.setattr(dbgap_folders, "downloaded", served(pages))
        with pytest.raises(RuntimeError, match="could not be downloaded.*Fetch again"):
            dbgap.fetch_source(tmp_path, {"sources": []})

    @pytest.mark.parametrize(
        ("failed_page", "served_page", "message", "unkept_path"),
        [
            (
                DBGAP_RELEASE_URL + DBGAP_DICTIONARY_FILE,
                b'<?xml version="1.0"?><data_table id="pht999999.v1"><variable',
                "not XML",
                f"{DBGAP_RELEASE}/{DBGAP_DICTIONARY_FILE}",
            ),
            (
                DBGAP_RELEASE_URL,
                MAINTENANCE_PAGE,
                "unexpected page",
                f"{DBGAP_RELEASE}/listing.html",
            ),
        ],
    )
    def test_a_download_that_is_not_its_page_is_not_kept(
        self,
        failed_page,
        served_page,
        message,
        unkept_path,
        pages,
        monkeypatch,
        tmp_path,
    ):
        """A dictionary cut short, or a maintenance page, stops the fetch and is not kept.

        So the next fetch asks for that page again, and reads it.
        """
        whole_pages = dict(pages)
        pages[failed_page] = served_page
        monkeypatch.setattr(dbgap_folders, "downloaded", served(pages))
        with pytest.raises(RuntimeError, match=message):
            dbgap.fetch_source(tmp_path, {"sources": []})
        assert not (tmp_path / unkept_path).exists()
        monkeypatch.setattr(dbgap_folders, "downloaded", served(whole_pages))
        _, _, counts = dbgap.fetch_source(tmp_path, {"sources": []})
        assert counts["tables"] == 1


def gwas_tsv(rows, header=tuple(gwas.COLUMNS)):
    """A ``gwas-efo-trait-mappings.tsv`` of (trait, term label, term IRI, parent label, parent IRI) rows."""
    lines = ["\t".join(header), *("\t".join(row) for row in rows)]
    return ("\n".join(lines) + "\n").encode()


KIDNEY_CANCER_ROWS = [
    (
        "Kidney cancer",
        "kidney cancer",
        f"{OBO}MONDO_9999904",
        "Cancer",
        f"{EFO}EFO_9999911",
    ),
    (
        "Kidney cancer",
        "renal carcinoma",
        f"{EFO}EFO_9999905",
        "Cancer",
        f"{EFO}EFO_9999911",
    ),
    (
        "Renal cell cancer",
        "renal carcinoma",
        f"{EFO}EFO_9999905",
        "Cancer",
        f"{EFO}EFO_9999911",
    ),
    (
        "Clear cell renal cell carcinoma",
        "renal carcinoma",
        f"{EFO}EFO_9999905",
        "Cancer",
        f"{EFO}EFO_9999911",
    ),
]


class TestGwas:
    """The GWAS Catalog's trait mappings."""

    def test_rows_get_their_terms_short_id_and_are_sorted_and_open(self, tmp_path):
        """read_mappings names the columns, and takes each term's id from the end of its IRI.

        It sorts the rows by trait and term id, and marks every row open.
        """
        path = tmp_path / "gwas-efo-trait-mappings.tsv"
        path.write_bytes(
            gwas_tsv(
                [
                    KIDNEY_CANCER_ROWS[1],
                    (
                        "Childhood onset asthma",
                        "childhood onset asthma",
                        f"{OBO}MONDO_9999907",
                        "Other disease",
                        f"{EFO}EFO_9999912",
                    ),
                ]
            )
        )
        assert gwas.read_mappings(path).to_dict("records") == [
            {
                "trait": "Childhood onset asthma",
                "term_label": "childhood onset asthma",
                "term_id": "MONDO_9999907",
                "term_iri": f"{OBO}MONDO_9999907",
                "parent_label": "Other disease",
                "parent_iri": f"{EFO}EFO_9999912",
                "open": True,
            },
            {
                "trait": "Kidney cancer",
                "term_label": "renal carcinoma",
                "term_id": "EFO_9999905",
                "term_iri": f"{EFO}EFO_9999905",
                "parent_label": "Cancer",
                "parent_iri": f"{EFO}EFO_9999911",
                "open": True,
            },
        ]

    def test_a_quote_mark_is_text(self, tmp_path):
        """A trait that begins with a quote mark keeps it."""
        path = tmp_path / "gwas-efo-trait-mappings.tsv"
        path.write_bytes(
            gwas_tsv(
                [
                    (
                        '"Sugar" intake',
                        "sugar consumption measurement",
                        f"{EFO}EFO_9999908",
                        "Other measurement",
                        f"{EFO}EFO_9999913",
                    )
                ]
            )
        )
        assert gwas.read_mappings(path).trait.tolist() == ['"Sugar" intake']

    def test_a_file_without_a_column_is_refused(self, tmp_path):
        """A release file that lacks one of COLUMNS is refused, with the column named."""
        path = tmp_path / "gwas-efo-trait-mappings.tsv"
        path.write_bytes(
            gwas_tsv(
                [("Kidney cancer", "renal carcinoma", "Cancer", "")],
                header=("Disease trait", "EFO term", "Parent term", "Parent URI"),
            )
        )
        with pytest.raises(ValueError, match="has no column EFO URI"):
            gwas.read_mappings(path)

    def test_the_fetch_reads_the_release_that_the_manifest_pins(
        self, monkeypatch, tmp_path
    ):
        """fetch_source reads the pinned date's folder in the archive, and keeps the file under its date.

        It records the file's SHA-256, and counts its mappings, traits and
        terms: 4 rows, of 3 traits ("Kidney cancer" twice), mapped to 2 terms.
        """
        url = (
            "https://ftp.ebi.ac.uk/pub/databases/gwas/releases/2099/01/31/"
            "gwas-efo-trait-mappings.tsv"
        )
        release_file = gwas_tsv(KIDNEY_CANCER_ROWS)
        monkeypatch.setattr(gwas, "downloaded", served({url: release_file}))
        manifest = {"sources": [{"name": gwas.RELEASE, "version": "2099-01-31"}]}
        tables, found, counts = gwas.fetch_source(tmp_path, manifest)
        assert (
            tmp_path / "gwas-efo-trait-mappings-2099-01-31.tsv"
        ).read_bytes() == release_file
        assert found == [
            {
                "role": "release",
                "name": gwas.RELEASE,
                "location": url,
                "version": "2099-01-31",
                "sha256": hashlib.sha256(release_file).hexdigest(),
                "license": gwas.LICENSE,
                "citation": gwas.CITATION,
            }
        ]
        assert (len(tables["mappings"]), counts) == (
            4,
            {"mappings": 4, "traits": 3, "terms": 2},
        )


class TestCommon:
    """The helpers that the source readers share."""

    def test_a_new_value_is_closed_and_reported(self, capsys):
        """open_where reads a value in neither list as not open, and prints it with its count."""
        found = common.open_where(
            pd.Series(["yes", "no", "maybe", "maybe"]), {"yes"}, {"no"}, "abcd_field"
        )
        assert found.tolist() == [True, False, False, False]
        printed = capsys.readouterr().out
        assert "'maybe' on 2 items" in printed
        assert "'no'" not in printed


TABLE = pd.DataFrame({"id": ["a1", "a2"], "open": [True, False]})


class TestWriteAndRead:
    """Writing a source's tables, and reading them back."""

    def test_round_trip_and_content_hash(self, tmp_path):
        """read_source reads back the tables that write_source writes, unchanged.

        The manifest holds each table's file and content SHA-256, and the counts as the
        fetch gives them.
        """
        directory = tmp_path / "sources" / "abcd-source"
        directory.mkdir(parents=True)
        manifest = sources.write_source(
            directory, "abcd-source", "1", {"items": TABLE}, [], {"not_open": 1}
        )
        assert manifest["counts"] == {"not_open": 1}
        assert manifest["files"]["items.parquet"][
            "content_sha256"
        ] == manifests.table_sha256(TABLE)
        assert manifest["files"]["items.parquet"]["sha256"] == manifests.file_sha256(
            directory / "items.parquet"
        )
        tables, read = sources.read_source(tmp_path, "abcd-source")
        pd.testing.assert_frame_equal(tables["items"], TABLE)
        assert read == manifest

    def test_texts_that_look_missing_stay_texts(self, tmp_path):
        """Texts that look missing, for example the labels None and N/A, read back as written.

        An empty text, and true or false, read back as written too.
        """
        table = pd.DataFrame(
            {"label": ["None", "N/A", "NA", ""], "open": [True, False, True, False]}
        )
        directory = tmp_path / "sources" / "abcd-source"
        directory.mkdir(parents=True)
        sources.write_source(directory, "abcd-source", "1", {"values": table}, [], {})
        tables, _ = sources.read_source(tmp_path, "abcd-source")
        pd.testing.assert_frame_equal(tables["values"], table)

    def test_a_table_checksum_does_not_depend_on_the_system(self, monkeypatch):
        """A table's checksum is the same where lines end with \\r\\n, as on Windows."""
        before = manifests.table_sha256(TABLE)
        monkeypatch.setattr("os.linesep", "\r\n")
        assert manifests.table_sha256(TABLE) == before

    def test_a_streamed_checksum_is_that_of_the_whole_text(self):
        """A large table's SHA-256, hashed piece by piece, is that of its schema line and CSV text.

        The "É" of "Éfgh" takes two bytes in UTF-8, so the bytes are checked
        too.
        """
        table = pd.DataFrame(
            {"code": range(120_000), "name": ["Abcd", "Éfgh"] * 60_000}
        )
        text = (
            manifests.schema_line(table)
            + "\n"
            + table.to_csv(index=False, lineterminator="\n", na_rep=manifests.MISSING)
        )
        assert (
            manifests.table_sha256(table)
            == hashlib.sha256(text.encode("utf-8")).hexdigest()
        )

    def test_a_known_table_has_a_known_checksum(self):
        """The checksum of a fixed table is pinned, so a change of its format shows."""
        table = pd.DataFrame(
            {
                "label": ["Mild", "", None],
                "position": [1, 2, 3],
                "open": [True, False, True],
            }
        )
        assert manifests.table_sha256(table) == (
            "7d0e4cd57c449f9654fa824c5bb1e0e6dc6de714ddfbb477a30985941f3bac8b"  # pragma: allowlist secret
        )

    def test_a_type_changes_the_checksum(self):
        """A boolean and the same value as a text give different checksums."""
        flag = pd.DataFrame({"open": [True, False]})
        text = pd.DataFrame({"open": ["True", "False"]})
        assert manifests.table_sha256(flag) != manifests.table_sha256(text)

    def test_a_missing_value_differs_from_an_empty_text(self):
        """A missing value and an empty text give different checksums."""
        missing = pd.DataFrame({"label": ["Mild", None]})
        empty = pd.DataFrame({"label": ["Mild", ""]})
        assert manifests.table_sha256(missing) != manifests.table_sha256(empty)

    def test_the_text_of_the_missing_marker_differs_from_a_missing_value(self):
        """A text that reads like the missing-value marker keeps its own checksum."""
        missing = pd.DataFrame({"label": ["Mild", None]})
        marker_text = pd.DataFrame({"label": ["Mild", "\\N"]})
        assert manifests.table_sha256(missing) != manifests.table_sha256(marker_text)

    @pytest.mark.parametrize("values", [[True, None], [1, None]])
    def test_a_column_of_objects_that_are_not_texts_has_a_checksum(self, values):
        """pandas holds True or 1 beside None as objects, and the checksum still reads them."""
        held_as_objects = pd.DataFrame({"open": pd.Series(values, dtype=object)})
        as_text = pd.DataFrame({"open": [str(values[0]), None]})
        assert manifests.table_sha256(held_as_objects) != manifests.table_sha256(
            as_text
        )

    def test_an_empty_column_has_one_checksum(self):
        """An empty column's checksum does not depend on how pandas holds it."""
        held_as_objects = pd.DataFrame({"label": pd.Series([], dtype=object)})
        held_as_text = pd.DataFrame({"label": pd.Series([], dtype="string[pyarrow]")})
        assert manifests.table_sha256(held_as_objects) == manifests.table_sha256(
            held_as_text
        )

    def test_a_changed_table_is_refused(self, tmp_path):
        """read_source refuses a table whose content changed since its fetch."""
        directory = tmp_path / "sources" / "abcd-source"
        directory.mkdir(parents=True)
        sources.write_source(directory, "abcd-source", "1", {"items": TABLE}, [], {})
        TABLE.head(1).to_parquet(directory / "items.parquet", index=False)
        with pytest.raises(ValueError, match="items.parquet"):
            sources.read_source(tmp_path, "abcd-source")

    def test_a_rewritten_table_file_is_refused(self, tmp_path):
        """read_source refuses a table written again, with the same content but other bytes."""
        directory = tmp_path / "sources" / "abcd-source"
        directory.mkdir(parents=True)
        sources.write_source(directory, "abcd-source", "1", {"items": TABLE}, [], {})
        TABLE.to_parquet(directory / "items.parquet", index=False, compression="gzip")
        with pytest.raises(ValueError, match="items.parquet differs from its manifest"):
            sources.read_source(tmp_path, "abcd-source")

    def test_another_version_than_committed_is_a_warning(
        self, monkeypatch, capsys, tmp_path
    ):
        """read_source reads a fetch of another version than the committed one, with a warning."""
        folder = tmp_path / "manifests"
        folder.mkdir()
        (folder / "abcd-source.json").write_text(json.dumps({"version": "2"}))
        monkeypatch.setattr(sources, "MANIFESTS", folder)
        directory = tmp_path / "sources" / "abcd-source"
        directory.mkdir(parents=True)
        sources.write_source(directory, "abcd-source", "1", {"items": TABLE}, [], {})
        sources.read_source(tmp_path, "abcd-source")
        assert "is version 1, and the committed manifest is version 2" in (
            capsys.readouterr().err
        )

    def test_an_unfetched_source_names_the_command(self, tmp_path):
        """read_source says how to fetch a source that was never fetched."""
        with pytest.raises(
            FileNotFoundError, match="sources fetch --source abcd-source"
        ):
            sources.read_source(tmp_path, "abcd-source")

    def test_a_missing_table_names_the_command(self, tmp_path):
        """read_source names a missing table that the manifest lists, and the fetch command."""
        directory = tmp_path / "sources" / "abcd-source"
        directory.mkdir(parents=True)
        sources.write_source(directory, "abcd-source", "1", {"items": TABLE}, [], {})
        (directory / "items.parquet").unlink()
        with pytest.raises(
            FileNotFoundError,
            match="items.parquet is missing. Run: .*--source abcd-source",
        ):
            sources.read_source(tmp_path, "abcd-source")

    def test_another_sources_manifest_is_refused(self, tmp_path):
        """read_source refuses a manifest that names another source."""
        directory = tmp_path / "sources" / "abcd-source"
        directory.mkdir(parents=True)
        written = sources.write_source(
            directory, "abcd-source", "1", {"items": TABLE}, [], {}
        )
        (directory / "manifest.json").write_text(
            json.dumps({**written, "source": "efgh-source"})
        )
        with pytest.raises(ValueError, match="manifest of source 'efgh-source'"):
            sources.read_source(tmp_path, "abcd-source")

    def test_a_manifest_without_its_files_names_the_command(self, tmp_path):
        """read_source refuses a manifest that records no files, and names the fetch command."""
        directory = tmp_path / "sources" / "abcd-source"
        directory.mkdir(parents=True)
        written = sources.write_source(
            directory, "abcd-source", "1", {"items": TABLE}, [], {}
        )
        del written["files"]
        (directory / "manifest.json").write_text(json.dumps(written))
        with pytest.raises(ValueError, match="KeyError.*Run: .*--source abcd-source"):
            sources.read_source(tmp_path, "abcd-source")


def fictional_source():
    """A fictional source of one table, read from the manifest's own pins."""
    source = MagicMock()
    source.fetch_source.side_effect = lambda downloads, manifest: (
        {"items": TABLE},
        manifest["sources"],
        {},
    )
    return source


class TestFetch:
    """Fetching sources against their committed manifests."""

    @pytest.fixture
    def folder(self, monkeypatch, tmp_path):
        """Pins-only manifests for two fictional sources, abcd-source and efgh-source."""
        folder = tmp_path / "manifests"
        folder.mkdir()
        for name in ("abcd-source", "efgh-source"):
            pin = {"role": "release", "name": f"{name} release", "version": "1"}
            (folder / f"{name}.json").write_text(
                json.dumps({"version": "1", "files": {}, "sources": [pin]})
            )
        monkeypatch.setattr(sources, "MANIFESTS", folder)
        monkeypatch.setattr(sources.manifests, "committed_version", lambda *_: None)
        return folder

    def test_a_first_fetch_needs_accepting(self, folder, monkeypatch, tmp_path):
        """Against a pins-only manifest, a fetch differs until accepted, then matches."""
        monkeypatch.setitem(sources.FETCHERS, "abcd-source", fictional_source())
        inputs = tmp_path / "inputs"
        assert sources.fetch(["abcd-source"], inputs) == 1
        assert sources.fetch(["abcd-source"], inputs, update_manifest=True) == 0
        assert (inputs / "sources" / "abcd-source" / "items.parquet").exists()
        assert sources.fetch(["abcd-source"], inputs) == 0

    def test_a_refused_fetch_keeps_the_working_folder(
        self, folder, monkeypatch, tmp_path
    ):
        """A fetch that differs, without update_manifest, keeps the working folder as it was."""
        monkeypatch.setitem(sources.FETCHERS, "abcd-source", fictional_source())
        inputs = tmp_path / "inputs"
        assert sources.fetch(["abcd-source"], inputs, update_manifest=True) == 0
        working = inputs / "sources" / "abcd-source"
        before = {path.name: path.read_bytes() for path in working.iterdir()}
        changed = MagicMock()
        changed.fetch_source.side_effect = lambda downloads, manifest: (
            {"items": TABLE.head(1)},
            manifest["sources"],
            {},
        )
        monkeypatch.setitem(sources.FETCHERS, "abcd-source", changed)
        assert sources.fetch(["abcd-source"], inputs) == 1
        assert {path.name: path.read_bytes() for path in working.iterdir()} == before
        assert [path.name for path in working.parent.iterdir()] == ["abcd-source"]

    def test_a_table_that_a_new_version_drops_is_gone(
        self, folder, monkeypatch, tmp_path
    ):
        """fetch replaces the folder whole, so a table that the new fetch lacks is gone."""
        two = MagicMock()
        two.fetch_source.side_effect = lambda downloads, manifest: (
            {"items": TABLE, "extra": TABLE},
            manifest["sources"],
            {},
        )
        monkeypatch.setitem(sources.FETCHERS, "abcd-source", two)
        inputs = tmp_path / "inputs"
        assert sources.fetch(["abcd-source"], inputs, update_manifest=True) == 0
        monkeypatch.setitem(sources.FETCHERS, "abcd-source", fictional_source())
        assert sources.fetch(["abcd-source"], inputs, update_manifest=True) == 0
        assert not (inputs / "sources" / "abcd-source" / "extra.parquet").exists()

    def test_a_failing_source_does_not_stop_the_others(
        self, folder, monkeypatch, capsys, tmp_path
    ):
        """fetch reports a source that it cannot fetch, and still fetches the next source."""
        broken = MagicMock()
        broken.fetch_source.side_effect = FileNotFoundError("no abcd-source download")
        monkeypatch.setitem(sources.FETCHERS, "abcd-source", broken)
        monkeypatch.setitem(sources.FETCHERS, "efgh-source", fictional_source())
        inputs = tmp_path / "inputs"
        assert (
            sources.fetch(["abcd-source", "efgh-source"], inputs, update_manifest=True)
            == 1
        )
        assert (
            "abcd-source not fetched: FileNotFoundError: no abcd-source download"
            in (capsys.readouterr().err)
        )
        assert (inputs / "sources" / "efgh-source" / "items.parquet").exists()


# The ids of the SPDX license list, https://spdx.org/licenses/, that the
# sources use. A source with another listed license adds its id here. Other
# terms are a LicenseRef- id.
SPDX_IDS = {"CC-BY-3.0", "CC-BY-4.0", "CC0-1.0"}
LICENSE_REF = re.compile(r"LicenseRef-[A-Za-z0-9.-]+")


class TestLicenses:
    """Every license that a fetch records is an SPDX license expression."""

    @pytest.mark.parametrize("name", sorted(sources.FETCHERS))
    def test_each_source_license_is_spdx(self, name):
        """A source's LICENSE is an id of the SPDX list, a LicenseRef- id, or NONE.

        So a misspelt id, for example CC-BY4.0, fails.
        """
        module = sources.FETCHERS[name]
        licenses = getattr(module, "LICENSE_IDS", {}).values() or [module.LICENSE]
        for license_ in licenses:
            assert (
                license_ == "NONE"
                or license_ in SPDX_IDS
                or LICENSE_REF.fullmatch(license_)
            ), license_


class TestCommandLine:
    """The `sources fetch` command."""

    def test_an_unknown_source_is_an_error(self):
        """`sources fetch --source` accepts only the sources there are."""
        with pytest.raises(SystemExit):
            main(["sources", "fetch", "--source", "abcd-source"])

    def test_a_source_that_cannot_be_fetched_is_reported(
        self, monkeypatch, capsys, tmp_path
    ):
        """`sources fetch` names what is missing for a source that it cannot fetch, and exits 1."""
        monkeypatch.delenv("LOINC_USERNAME", raising=False)
        assert (
            main(["sources", "fetch", "--source", "loinc", "--inputs", str(tmp_path)])
            == 1
        )
        assert "LOINC_USERNAME" in capsys.readouterr().err
