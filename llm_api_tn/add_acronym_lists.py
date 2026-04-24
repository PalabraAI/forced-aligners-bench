#!/usr/bin/env python3
"""Patch all rules.yaml files with per-language acronym keep/expand lists.

Idempotent: re-running just refreshes the lists.
"""

from __future__ import annotations

from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).parent

# Universal set — acronyms that are read as single words almost everywhere.
UNIVERSAL_AS_WORDS = [
    "NASA", "NATO", "UNESCO", "UNICEF", "OPEC", "FIFA", "UEFA",
    "IKEA", "ASUS", "AIDS", "SARS", "COVID",
]

ACRONYM_DATA: dict[str, dict[str, list[str]]] = {
    "en-US": {
        "as_words": UNIVERSAL_AS_WORDS + [
            "NAFTA", "ASCII", "RADAR", "LASER", "SCUBA", "POTUS", "SCOTUS",
            "JPEG", "GIF", "MIDI", "WiFi", "Wi-Fi",
        ],
        "letter_by_letter": [
            "FBI", "CIA", "USA", "UK", "EU", "UN", "DNA", "RNA",
            "CEO", "CFO", "CTO", "HIV", "URL", "API", "SQL", "USB",
            "HTML", "CSS", "JSON", "XML", "PDF", "GMT", "UTC",
            "BBC", "CNN", "NBC", "ABC", "CBS",
            "IT", "AI", "ML", "TV", "PC", "AC", "DC",
            "GDP", "ATM", "NBA", "NFL", "NHL", "MLB",
            "IBM", "IRS", "DMV", "DNS", "CPU", "GPU", "RAM",
        ],
    },
    "de-DE": {
        "as_words": UNIVERSAL_AS_WORDS + [
            "ADAC", "TÜV", "DAAD", "STASI", "BAföG", "Gestapo",
        ],
        "letter_by_letter": [
            "BMW", "IBM", "IT", "EU", "USA", "UK", "UN", "ARD", "ZDF",
            "ICE", "IC", "ABS", "AGB", "GmbH", "AG", "KG", "WG",
            "DB", "PC", "TV", "AfD", "CDU", "SPD", "FDP", "CSU",
            "DDR", "BRD", "DNS", "HIV", "URL", "PDF", "USB",
        ],
    },
    "fr-FR": {
        "as_words": UNIVERSAL_AS_WORDS + [
            "OTAN", "ONU", "OMS", "UNESCO", "UNICEF", "OPEP",
            "FNAC", "SIDA", "OVNI", "ZUP", "BCBG",
        ],
        "letter_by_letter": [
            "SNCF", "RATP", "CNRS", "TGV", "EDF", "UE", "USA", "UK",
            "ONG", "HLM", "BTP", "OGM", "PIB", "TVA",
            "CGT", "CSG", "RTT", "SMIC", "PACS", "CAF", "CDI", "CDD",
            "PDG", "BP", "RIB", "IBAN", "CV", "PME", "PMI",
        ],
    },
    "es-MX": {
        "as_words": UNIVERSAL_AS_WORDS + [
            "OTAN", "ONU", "UNESCO", "UNICEF", "OPEP", "SIDA",
            "PEMEX", "CONACYT", "RENAPO",
        ],
        "letter_by_letter": [
            "EEUU", "EUA", "CIA", "FBI", "OMS", "UE", "UK",
            "UNAM", "IPN", "PRI", "PAN", "PRD", "IVA", "IPC",
            "SEP", "IMSS", "ISSSTE", "CNDH", "INEGI", "CFE",
            "PIB", "ONG", "OVNI", "RFC", "CURP", "ADN",
        ],
    },
    "it-IT": {
        "as_words": UNIVERSAL_AS_WORDS + [
            "ONU", "UNESCO", "UNICEF", "FAO", "ANSA", "CONSOB",
            "ENEA", "AIDS", "SIDA",
        ],
        "letter_by_letter": [
            "USA", "UK", "UE", "IBM", "FBI", "CIA", "RAI",
            "IVA", "PIB", "TG", "TV", "PC", "IT", "AI",
            "ISTAT", "ISEE", "SRL", "SPA", "SPID",
            "ACI", "INPS", "INAIL", "ASL", "ASP",
        ],
    },
    "nl-NL": {
        "as_words": UNIVERSAL_AS_WORDS + [
            "NAVO", "SOAP", "KNVB", "KLM", "AIDS", "RADAR",
        ],
        "letter_by_letter": [
            "VVD", "PvdA", "CDA", "D66", "SP", "BV", "NV", "KVK",
            "BTW", "PC", "TV", "HR", "DJ", "VN", "VS", "EU", "VK",
            "ANWB", "HBO", "MBO", "VMBO", "VWO", "HAVO",
            "URL", "PDF", "USB", "HIV", "DNA",
        ],
    },
    "pl-PL": {
        "as_words": UNIVERSAL_AS_WORDS + [
            "SOLIDARNOŚĆ", "PEGASUS", "OTAN",
        ],
        "letter_by_letter": [
            "USA", "UE", "ONZ", "PKP", "PZU", "ZUS", "IPN",
            "NBP", "PKN", "PKO", "PRL", "PKW", "PKB",
            "UJ", "UW", "AGH", "NIP", "PESEL", "RP",
            "GUS", "MEN", "MSZ", "URL", "PDF", "DNA",
        ],
    },
    "tr-TR": {
        "as_words": UNIVERSAL_AS_WORDS + [
            "TÜBİTAK", "TÜRKSAT", "TÜSİAD", "OSCE",
        ],
        "letter_by_letter": [
            "TBMM", "ABD", "AB", "BM", "MİT", "TSK", "THY", "TRT",
            "TCK", "KDV", "GSM", "PTT", "IMF", "BDDK", "SPK",
            "TL", "TC", "DSİ", "MEB", "YÖK", "ÖSYM", "TÜİK",
            "URL", "PDF", "DNA", "HIV",
        ],
    },
    "pt-BR": {
        "as_words": UNIVERSAL_AS_WORDS + [
            "OTAN", "ONU", "UNESCO", "UNICEF", "OPEP", "OMS",
            "PETROBRAS", "VALE", "EMBRAER", "IPEA",
        ],
        "letter_by_letter": [
            "EUA", "CIA", "FBI", "ONG", "CPF", "CNPJ", "RG",
            "SUS", "INSS", "IBGE", "USP", "UERJ", "UFRJ",
            "PIB", "PIS", "ICMS", "TV", "PC", "IT", "AI",
            "UE", "UK", "CLT", "IPI", "CEP", "DDD",
            "URL", "PDF", "DNA", "HIV",
        ],
    },
    "ru-RU": {
        "as_words": UNIVERSAL_AS_WORDS + [
            "НАТО", "НАСА", "ЮНЕСКО", "ЮНИСЕФ", "ОПЕК",
            "ФИФА", "УЕФА", "ИКЕА", "СПИД", "ЗАГС", "ОМОН",
            "ГУЛАГ", "ТАСС",
        ],
        "letter_by_letter": [
            "США", "СССР", "ФБР", "ЦРУ", "КГБ", "ФСБ",
            "ВВП", "ЕС", "ООН", "СМИ", "РФ", "МВД", "МИД",
            "МВФ", "ВОЗ", "ВТО", "ВТБ", "РЖД", "МГУ", "МГИМО",
            "ДНК", "РНК", "ВИЧ", "URL", "PDF",
        ],
    },
    # Other seed languages (less critical for FLEURS, but included for completeness)
    "lt-LT": {
        "as_words": UNIVERSAL_AS_WORDS + ["NATO"],
        "letter_by_letter": [
            "JAV", "ES", "JT", "VRM", "URM", "VMI", "SODRA",
            "BMW", "IBM", "USA", "UK", "URL", "PDF",
        ],
    },
    "ja-JP": {
        # In Japanese, Latin acronyms are usually read as written (letter-by-letter in katakana)
        # but a few common ones are pronounced as words.
        "as_words": [
            "NASA", "NATO", "UNESCO", "FIFA", "UEFA", "IKEA",
            "ASUS", "AIDS", "SARS", "COVID", "JAXA", "JICA",
        ],
        "letter_by_letter": [
            "USA", "FBI", "CIA", "UK", "EU", "UN", "DNA",
            "CEO", "CPU", "GPU", "RAM", "HDD", "SSD",
            "NHK", "NTT", "JR", "ANA", "JAL",
            "URL", "PDF", "HTML", "CSS", "HIV",
        ],
    },
    "zh-CN": {
        "as_words": [
            "NASA", "NATO", "UNESCO", "FIFA", "UEFA", "IKEA",
            "ASUS", "AIDS", "SARS", "COVID",
        ],
        "letter_by_letter": [
            "USA", "FBI", "CIA", "UK", "EU", "UN", "DNA",
            "CEO", "CPU", "GPU", "RAM", "KTV", "MTV",
            "CCTV", "BBC", "CNN", "URL", "PDF", "HTML",
            "HIV", "BMW", "IBM", "WTO",
        ],
    },
}


def patch_rules_yaml(locale: str, as_words: list[str], letter_by_letter: list[str]) -> None:
    path = PROJECT_ROOT / "icl" / locale / "rules.yaml"
    if not path.exists():
        print(f"  SKIP: {path} not found")
        return

    with open(path) as f:
        data = yaml.safe_load(f)

    # Preserve key order: existing fields first, then the two new lists.
    data["acronyms_as_words"] = sorted(set(as_words))
    data["acronyms_letter_by_letter"] = sorted(set(letter_by_letter))

    with open(path, "w", encoding="utf-8") as f:
        yaml.dump(data, f, allow_unicode=True, default_flow_style=False, sort_keys=False)

    print(f"  {locale}: {len(as_words)} as-words, {len(letter_by_letter)} letter-by-letter")


def main():
    print("Patching rules.yaml files with acronym lists...")
    for locale, data in ACRONYM_DATA.items():
        patch_rules_yaml(locale, data["as_words"], data["letter_by_letter"])
    print("Done.")


if __name__ == "__main__":
    main()
