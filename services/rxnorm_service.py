"""Client for searching RxNorm concepts and retrieving their properties."""

from typing import Any

import requests


class RxNormServiceError(Exception):
    """Base exception for controlled RxNorm service failures."""


class InvalidDrugNameError(RxNormServiceError, ValueError):
    """Raised when a medication name is empty or invalid."""


class InvalidRxCUIError(RxNormServiceError, ValueError):
    """Raised when an RxCUI is empty or malformed."""


class RxNormNetworkError(RxNormServiceError):
    """Raised when a request to RxNorm cannot be completed."""


class RxNormAPIError(RxNormServiceError):
    """Raised when RxNorm returns an HTTP or response-format error."""


class RxNormService:
    """Search the public RxNorm API and retrieve concept properties."""

    BASE_URL = "https://rxnav.nlm.nih.gov/REST"
    DEFAULT_TIMEOUT = 10.0

    def __init__(self, timeout: float = DEFAULT_TIMEOUT) -> None:
        """Create a client with a finite HTTP timeout."""
        self.timeout = timeout

    def search_drug(self, drug_name: str) -> list[dict[str, str]]:
        """Return RxNorm concepts matching a name, or an empty list if none match.

        ``InvalidDrugNameError``, ``RxNormNetworkError``, and ``RxNormAPIError``
        distinguish invalid input from network and API failures.
        """
        name = self._validate_drug_name(drug_name)
        payload = self._request_json("/drugs.json", {"name": name})

        if not isinstance(payload, dict):
            raise RxNormAPIError("RxNorm returned an unexpected search response.")

        drug_group = payload.get("drugGroup")
        if drug_group is None:
            return []
        if not isinstance(drug_group, dict):
            raise RxNormAPIError("RxNorm returned an invalid drugGroup.")

        concept_groups = drug_group.get("conceptGroup")
        if concept_groups is None:
            return []
        if not isinstance(concept_groups, list):
            raise RxNormAPIError("RxNorm returned invalid concept groups.")

        drugs_by_rxcui: dict[str, dict[str, str]] = {}
        for concept_group in concept_groups:
            if not isinstance(concept_group, dict):
                raise RxNormAPIError("RxNorm returned an invalid concept group.")

            concepts = concept_group.get("conceptProperties")
            if concepts is None:
                continue
            if not isinstance(concepts, list):
                raise RxNormAPIError("RxNorm returned invalid concept properties.")

            for concept in concepts:
                if not isinstance(concept, dict):
                    raise RxNormAPIError("RxNorm returned an invalid concept.")
                rxcui = concept.get("rxcui")
                concept_name = concept.get("name")
                if not isinstance(rxcui, str) or not rxcui.strip():
                    raise RxNormAPIError("RxNorm returned a concept without an RxCUI.")
                if not isinstance(concept_name, str) or not concept_name.strip():
                    raise RxNormAPIError("RxNorm returned a concept without a name.")

                result = {
                    "name": concept_name.strip(),
                    "rxcui": rxcui.strip(),
                }
                synonym = concept.get("synonym")
                if isinstance(synonym, str) and synonym.strip():
                    result["synonym"] = synonym.strip()

                existing = drugs_by_rxcui.get(result["rxcui"])
                if existing is None:
                    drugs_by_rxcui[result["rxcui"]] = result
                elif "synonym" not in existing and "synonym" in result:
                    existing["synonym"] = result["synonym"]

        return list(drugs_by_rxcui.values())

    def get_drug_details(self, rxcui: str) -> dict[str, Any] | None:
        """Return all available RxNorm properties, or ``None`` if not found.

        Invalid identifiers raise ``InvalidRxCUIError``. Network and malformed
        API responses raise ``RxNormNetworkError`` or ``RxNormAPIError``.
        """
        normalized_rxcui = self._validate_rxcui(rxcui)
        payload = self._request_json(
            f"/rxcui/{normalized_rxcui}/allProperties.json",
            {"prop": "all"},
            not_found_is_none=True,
        )
        if payload is None:
            return None
        if not isinstance(payload, dict):
            raise RxNormAPIError("RxNorm returned an unexpected details response.")

        property_group = payload.get("propConceptGroup")
        if property_group is None:
            return None
        if not isinstance(property_group, dict):
            raise RxNormAPIError("RxNorm returned an invalid property group.")

        concepts = property_group.get("propConcept")
        if concepts is None:
            return None
        if not isinstance(concepts, list):
            raise RxNormAPIError("RxNorm returned invalid concept properties.")

        properties: dict[str, str] = {}
        for concept in concepts:
            if not isinstance(concept, dict):
                raise RxNormAPIError("RxNorm returned an invalid property.")
            prop_name = concept.get("propName")
            prop_value = concept.get("propValue")
            if not isinstance(prop_name, str) or not prop_name:
                raise RxNormAPIError("RxNorm returned a property without a name.")
            if not isinstance(prop_value, str):
                raise RxNormAPIError("RxNorm returned a property without a value.")
            properties[prop_name] = prop_value

        if not properties:
            return None
        return {"rxcui": normalized_rxcui, "properties": properties}

    def get_candidate_details(
        self, candidate: dict[str, str]
    ) -> dict[str, Any]:
        """Add available pharmaceutical properties to one RxNorm candidate."""
        rxcui = candidate.get("rxcui")
        name = candidate.get("name")
        if not isinstance(rxcui, str) or not rxcui.strip():
            raise InvalidRxCUIError("The RxCUI must be a non-empty numeric string.")
        if not isinstance(name, str) or not name.strip():
            raise InvalidDrugNameError("The medication name must not be empty.")

        details = self.get_drug_details(rxcui)
        properties = details.get("properties", {}) if details is not None else {}
        normalized_properties = {
            key.casefold(): value
            for key, value in properties.items()
            if isinstance(key, str) and isinstance(value, str)
        }
        return {
            "name": name.strip(),
            "normalized_name": name.strip(),
            "rxcui": rxcui.strip(),
            "synonym": (
                candidate.get("synonym").strip()
                if isinstance(candidate.get("synonym"), str)
                and candidate["synonym"].strip()
                else None
            ),
            "dosage": self._first_property(
                normalized_properties,
                ("strength", "dose strength", "dose amount"),
            ),
            "form": self._first_property(
                normalized_properties,
                ("dose form", "form"),
            ),
            "brand": self._first_property(
                normalized_properties,
                ("brand name", "brand"),
            ),
            "active_ingredients": self.get_active_ingredients(rxcui),
        }

    def get_active_ingredients(self, rxcui: str) -> list[str]:
        """Return unique RxNorm ingredients with TTY=IN for a concept."""
        normalized_rxcui = self._validate_rxcui(rxcui)
        payload = self._request_json(
            f"/rxcui/{normalized_rxcui}/related.json",
            {"tty": "IN"},
        )
        if not isinstance(payload, dict):
            raise RxNormAPIError("RxNorm returned an unexpected ingredients response.")

        related_group = payload.get("relatedGroup")
        if not isinstance(related_group, dict):
            raise RxNormAPIError("RxNorm returned an invalid related group.")
        concept_groups = related_group.get("conceptGroup")
        if concept_groups is None:
            return []
        if not isinstance(concept_groups, list):
            raise RxNormAPIError("RxNorm returned invalid ingredient groups.")

        ingredients: list[str] = []
        seen: set[str] = set()
        for concept_group in concept_groups:
            if not isinstance(concept_group, dict):
                raise RxNormAPIError("RxNorm returned an invalid ingredient group.")
            if concept_group.get("tty") != "IN":
                continue
            concepts = concept_group.get("conceptProperties")
            if concepts is None:
                continue
            if not isinstance(concepts, list):
                raise RxNormAPIError("RxNorm returned invalid ingredient concepts.")
            for concept in concepts:
                if not isinstance(concept, dict):
                    raise RxNormAPIError("RxNorm returned an invalid ingredient.")
                name = concept.get("name")
                if not isinstance(name, str) or not name.strip():
                    raise RxNormAPIError(
                        "RxNorm returned an ingredient without a name."
                    )
                normalized_name = " ".join(name.strip().casefold().split())
                if normalized_name not in seen:
                    seen.add(normalized_name)
                    ingredients.append(normalized_name)
        return ingredients

    def normalize_drug_name(self, drug_name: str) -> dict[str, Any]:
        """Return an exact RxNorm match, an ambiguity, or an explicit no-match.

        Exact case-insensitive matches on the RxNorm name or synonym are
        preferred. Multiple exact concepts (or multiple non-exact candidates)
        are reported as ambiguous instead of selecting one arbitrarily.
        """
        name = self._validate_drug_name(drug_name)
        results = self.search_drug(name)
        if not results:
            return {"status": "not_found", "matches": []}

        normalized_name = self._normalize_text(name)
        exact_matches = [
            drug
            for drug in results
            if self._is_exact_match(drug, normalized_name)
        ]
        if len(exact_matches) == 1:
            match = exact_matches[0]
            return {
                "status": "matched",
                "name": match["name"],
                "rxcui": match["rxcui"],
            }
        if len(exact_matches) > 1:
            return {"status": "ambiguous", "matches": exact_matches}
        if len(results) > 1:
            return {"status": "ambiguous", "matches": results}
        return {"status": "not_found", "matches": []}

    def _request_json(
        self,
        endpoint: str,
        params: dict[str, str],
        *,
        not_found_is_none: bool = False,
    ) -> Any:
        """Perform one bounded RxNorm request and decode its JSON response."""
        try:
            response = requests.get(
                f"{self.BASE_URL}{endpoint}",
                params=params,
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            raise RxNormNetworkError("Could not connect to the RxNorm API.") from exc

        if response.status_code == 404 and not_found_is_none:
            return None
        if response.status_code >= 400:
            try:
                response.raise_for_status()
            except requests.HTTPError as exc:
                raise RxNormAPIError(
                    f"RxNorm returned HTTP {response.status_code}."
                ) from exc
            raise RxNormAPIError(f"RxNorm returned HTTP {response.status_code}.")

        try:
            return response.json()
        except ValueError as exc:
            raise RxNormAPIError("RxNorm returned invalid JSON.") from exc

    @staticmethod
    def _validate_drug_name(drug_name: str) -> str:
        """Strip and validate a medication name."""
        if not isinstance(drug_name, str) or not drug_name.strip():
            raise InvalidDrugNameError("The medication name must not be empty.")
        return drug_name.strip()

    @staticmethod
    def _validate_rxcui(rxcui: str) -> str:
        """Strip and validate a numeric RxCUI."""
        if not isinstance(rxcui, str) or not rxcui.strip().isdigit():
            raise InvalidRxCUIError("The RxCUI must be a non-empty numeric string.")
        return rxcui.strip()

    @staticmethod
    def _normalize_text(value: str) -> str:
        """Normalize case and whitespace for exact name comparisons."""
        return " ".join(value.casefold().split())

    @classmethod
    def _is_exact_match(cls, drug: dict[str, str], normalized_name: str) -> bool:
        """Match an exact RxNorm name, synonym, or explicit brand label."""
        if cls._normalize_text(drug["name"]) == normalized_name:
            return True

        synonym = drug.get("synonym")
        if isinstance(synonym, str):
            normalized_synonym = cls._normalize_text(synonym)
            if normalized_synonym == normalized_name:
                return True
            brand_prefix = synonym.split("(", 1)[0].strip()
            if cls._normalize_text(brand_prefix) == normalized_name:
                return True

        name = drug["name"]
        bracket_start = name.rfind("[")
        if bracket_start >= 0 and name.endswith("]"):
            bracket_brand = name[bracket_start + 1 : -1]
            if cls._normalize_text(bracket_brand) == normalized_name:
                return True
        return False

    @staticmethod
    def _first_property(
        properties: dict[str, str], names: tuple[str, ...]
    ) -> str | None:
        """Return the first available property without inferring missing data."""
        for name in names:
            value = properties.get(name)
            if value and value.strip():
                return value.strip()
        return None
