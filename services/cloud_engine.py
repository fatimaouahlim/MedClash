"""Orchestrate medication identification and source-backed safety information."""

import re
from itertools import combinations
from typing import Any

from services.cloud_ocr import CloudOCRService
from services.gemini_service import GeminiService
from services.interaction_rules import match_interaction_rule
from services.openfda_service import OpenFDAService
from services.rxnorm_service import (
    InvalidDrugNameError,
    RxNormAPIError,
    RxNormNetworkError,
    RxNormService,
    RxNormServiceError,
)


class CloudEngine:
    """Coordinate Cloud RxNorm, OpenFDA, Gemini, and confirmed OCR results.

    OpenFDA label sections are per-product information and do not by
    themselves establish an interaction between a particular pair. The engine
    uses only explicit pair evidence with provenance and a reference.
    """

    def __init__(
        self,
        rxnorm_service: Any | None = None,
        openfda_service: Any | None = None,
        gemini_service: Any | None = None,
        ocr_service: Any | None = None,
    ) -> None:
        """Receive test doubles or create service clients without network calls."""
        self.rxnorm_service = (
            rxnorm_service if rxnorm_service is not None else RxNormService()
        )
        self.openfda_service = (
            openfda_service if openfda_service is not None else OpenFDAService()
        )
        self.gemini_service = (
            gemini_service if gemini_service is not None else GeminiService()
        )
        self.ocr_service = ocr_service if ocr_service is not None else CloudOCRService()

    def resolve_medications(
        self, medications: list[str]
    ) -> dict[str, Any]:
        """Resolve RxNorm candidates without starting OpenFDA or Gemini analysis."""
        validation_error = self._validate_names(medications, None)
        if validation_error is not None:
            return self._result(
                "error",
                medications=[],
                warnings=[],
                interaction_analysis=self._no_evidence_analysis([]),
                errors=[validation_error],
                requires_user_confirmation=True,
                source=[],
            )

        output_medications: list[dict[str, Any]] = []
        errors: list[dict[str, Any]] = []
        warnings: list[dict[str, Any]] = []
        for original_name in medications:
            medication: dict[str, Any] = {
                "original_name": original_name,
                "identity_status": "awaiting_user_confirmation",
                "normalized_name": None,
                "rxcui": None,
                "candidates": [],
                "safety_information": None,
            }
            try:
                identity = self.rxnorm_service.normalize_drug_name(original_name)
            except InvalidDrugNameError:
                medication["identity_status"] = "invalid_input"
                errors.append(
                    self._error(
                        "rxnorm",
                        "invalid_input",
                        "RxNorm requires a non-empty medication name.",
                        medication=original_name,
                    )
                )
                output_medications.append(medication)
                continue
            except RxNormNetworkError:
                medication["identity_status"] = "error"
                errors.append(
                    self._error(
                        "rxnorm",
                        "network_error",
                        "Could not connect to RxNorm.",
                        medication=original_name,
                    )
                )
                output_medications.append(medication)
                continue
            except RxNormAPIError:
                medication["identity_status"] = "error"
                errors.append(
                    self._error(
                        "rxnorm",
                        "api_error",
                        "RxNorm returned an API or response error.",
                        medication=original_name,
                    )
                )
                output_medications.append(medication)
                continue
            except RxNormServiceError:
                medication["identity_status"] = "error"
                errors.append(
                    self._error(
                        "rxnorm",
                        "service_error",
                        "RxNorm could not identify this medication.",
                        medication=original_name,
                    )
                )
                output_medications.append(medication)
                continue
            except Exception as exc:
                medication["identity_status"] = "error"
                errors.append(
                    self._error(
                        "rxnorm",
                        self._service_exception_code(exc),
                        self._service_exception_message(exc),
                        medication=original_name,
                        error_type=type(exc).__name__,
                    )
                )
                output_medications.append(medication)
                continue

            if not isinstance(identity, dict):
                medication["identity_status"] = "invalid_response"
                errors.append(
                    self._error(
                        "rxnorm",
                        "invalid_response",
                        "RxNorm returned an unexpected identity format.",
                        medication=original_name,
                    )
                )
                output_medications.append(medication)
                continue

            status = identity.get("status")
            if status == "not_found":
                medication["identity_status"] = "not_found"
                errors.append(
                    self._error(
                        "rxnorm",
                        "drug_not_found",
                        "RxNorm did not find this medication.",
                        medication=original_name,
                    )
                )
                output_medications.append(medication)
                continue
            if status == "matched":
                candidates = [
                    {
                        "name": identity.get("name"),
                        "rxcui": identity.get("rxcui"),
                    }
                ]
            elif status == "ambiguous":
                medication["identity_status"] = "ambiguous"
                matches = identity.get("matches")
                candidates = matches if isinstance(matches, list) else []
            else:
                medication["identity_status"] = "invalid_response"
                errors.append(
                    self._error(
                        "rxnorm",
                        "invalid_response",
                        "RxNorm returned an incomplete identity.",
                        medication=original_name,
                    )
                )
                output_medications.append(medication)
                continue

            enriched_candidates: list[dict[str, str | None]] = []
            for candidate in candidates:
                if not isinstance(candidate, dict):
                    continue
                try:
                    enriched = self.rxnorm_service.get_candidate_details(candidate)
                except Exception as exc:
                    enriched = {
                        "name": candidate.get("name"),
                        "normalized_name": candidate.get("name"),
                        "rxcui": candidate.get("rxcui"),
                        "synonym": candidate.get("synonym"),
                        "dosage": None,
                        "form": None,
                        "brand": None,
                        "active_ingredients": [],
                    }
                    errors.append(
                        self._error(
                            "rxnorm",
                            self._service_exception_code(exc),
                            "RxNorm candidate details are unavailable.",
                            medication=original_name,
                            error_type=type(exc).__name__,
                        )
                    )
                if (
                    isinstance(enriched.get("name"), str)
                    and enriched["name"].strip()
                    and isinstance(enriched.get("rxcui"), str)
                    and enriched["rxcui"].strip()
                ):
                    enriched_candidates.append(enriched)
            medication["candidates"] = enriched_candidates
            if not enriched_candidates:
                medication["identity_status"] = "invalid_response"
                errors.append(
                    self._error(
                        "rxnorm",
                        "invalid_response",
                        "RxNorm returned no usable candidates.",
                        medication=original_name,
                    )
                )
            output_medications.append(medication)

        unresolved = any(
            medication["identity_status"] not in ("matched", "ambiguous")
            for medication in output_medications
        )
        if unresolved:
            warnings.append(
                "Certaines identités RxNorm doivent être vérifiées avant l'analyse."
            )
        return self._result(
            "partial",
            medications=output_medications,
            warnings=warnings,
            interaction_analysis=self._no_evidence_analysis(medications),
            errors=errors,
            requires_user_confirmation=True,
            source=["RxNorm"],
        )

    def analyze_interactions(
        self,
        medications: list[str],
        *,
        foods: list[str] | None = None,
        user_confirmed: bool = False,
        confirmed_identities: list[dict[str, Any]] | None = None,
        verified_interaction_evidence: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Identify confirmed medicines and collect label data and pair evidence.

        ``user_confirmed`` must be true before any service is called. Optional
        interaction evidence is only used when each evidence item identifies
        exactly two requested participants and carries source information.
        """
        validation_error = self._validate_names(medications, foods)
        if validation_error is not None:
            return self._result(
                "error",
                medications=[],
                warnings=[],
                interaction_analysis=self._no_evidence_analysis([]),
                errors=[validation_error],
                requires_user_confirmation=True,
            )

        confirmed_by_name: dict[str, dict[str, Any]] = {}
        if confirmed_identities is not None:
            confirmation_error = self._validate_confirmed_identities(
                medications, confirmed_identities
            )
            if confirmation_error is not None:
                return self._result(
                    "partial",
                    medications=[
                        {
                            "original_name": name,
                            "identity_status": "awaiting_user_confirmation",
                            "normalized_name": None,
                            "rxcui": None,
                            "candidates": [],
                            "safety_information": None,
                        }
                        for name in medications
                    ],
                    warnings=[
                        "Sélectionnez exactement une correspondance RxNorm pour "
                        "chaque médicament."
                    ],
                    interaction_analysis=self._no_evidence_analysis(
                        list(medications) + list(foods or [])
                    ),
                    errors=[confirmation_error],
                    requires_user_confirmation=True,
                )
            confirmed_by_name = {
                self._normalize_name(item["original_name"]): item
                for item in confirmed_identities
            }

        participant_names = list(medications) + list(foods or [])
        if not user_confirmed:
            pending = [
                {
                    "original_name": name,
                    "identity_status": "awaiting_user_confirmation",
                    "normalized_name": None,
                    "rxcui": None,
                    "candidates": [],
                    "safety_information": None,
                }
                for name in medications
            ]
            return self._result(
                "partial",
                medications=pending,
                warnings=[
                    "Les médicaments doivent être confirmés par l'utilisateur "
                    "avant leur analyse."
                ],
                interaction_analysis=self._no_evidence_analysis(participant_names),
                errors=[],
                requires_user_confirmation=True,
            )

        output_medications: list[dict[str, Any]] = []
        errors: list[dict[str, Any]] = []
        warnings: list[dict[str, Any]] = []
        for original_name in medications:
            medication = self._identify_and_enrich(
                original_name,
                errors,
                warnings,
                confirmed_identity=confirmed_by_name.get(
                    self._normalize_name(original_name)
                ),
            )
            output_medications.append(medication)

        evidence_participants = participant_names + [
            medication["normalized_name"]
            for medication in output_medications
            if medication["identity_status"] == "matched"
        ]
        evidence, invalid_evidence = self._validate_evidence(
            verified_interaction_evidence, evidence_participants
        )
        errors.extend(invalid_evidence)

        interaction_analysis = self._analyze_pairs(
            output_medications,
            list(foods or []),
            evidence,
            errors,
        )

        unresolved_identity = any(
            medication["identity_status"] != "matched"
            for medication in output_medications
        )
        requires_confirmation = unresolved_identity
        incomplete_sources = any(
            medication["safety_information"] is None
            or medication["safety_information"].get("status") != "success"
            for medication in output_medications
            if medication["identity_status"] == "matched"
        )
        unsupported_pairs = interaction_analysis["status"] == "insufficient_data"
        has_errors = bool(errors)
        failed_identity_count = sum(
            medication["identity_status"]
            in ("error", "invalid_input", "invalid_response")
            for medication in output_medications
        )
        status = (
            "error"
            if has_errors
            and failed_identity_count == len(output_medications)
            and bool(output_medications)
            else "partial"
            if (
                has_errors
                or unresolved_identity
                or incomplete_sources
                or unsupported_pairs
            )
            else "success"
        )
        return self._result(
            status,
            medications=output_medications,
            warnings=warnings,
            interaction_analysis=interaction_analysis,
            errors=errors,
            requires_user_confirmation=requires_confirmation,
            source=self._sources_used(output_medications, interaction_analysis),
        )

    def analyze_prescription(
        self,
        ocr_result: dict[str, Any],
        *,
        confirmed_medications: list[dict[str, Any]] | None = None,
        foods: list[str] | None = None,
        verified_interaction_evidence: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Hold OCR output until the user confirms each identity and dosage.

        Confirmed records must include ``ocr_name``, ``name``,
        ``identity_confirmed=True``, ``dosage_confirmed=True``, and ``dosage``.
        ``dosage`` may be ``None`` only when the user explicitly confirms that
        no legible dosage is present.
        """
        if not isinstance(ocr_result, dict):
            return self._input_error("OCR result must be a dictionary.")

        extracted = ocr_result.get("medications")
        if not isinstance(extracted, list):
            return self._input_error("OCR result has no valid medications list.")

        if ocr_result.get("status") == "error":
            error = ocr_result.get("error")
            return self._result(
                "error",
                medications=[],
                warnings=ocr_result.get("warnings", []),
                interaction_analysis=self._no_evidence_analysis([]),
                errors=[
                    {
                        "stage": "ocr",
                        "code": (
                            error.get("code", "ocr_error")
                            if isinstance(error, dict)
                            else "ocr_error"
                        ),
                        "message": (
                            error.get("message", "OCR failed.")
                            if isinstance(error, dict)
                            else "OCR failed."
                        ),
                    }
                ],
                requires_user_confirmation=True,
                source=["Gemini Vision OCR"],
            )

        if not extracted:
            return self._result(
                "partial",
                medications=[],
                warnings=["Aucun médicament n'a été extrait par l'OCR."],
                interaction_analysis=self._no_evidence_analysis([]),
                errors=[],
                requires_user_confirmation=True,
                source=["Gemini Vision OCR"],
            )

        if ocr_result.get("requires_user_confirmation") is not True or any(
            not isinstance(item, dict) or item.get("needs_confirmation") is not True
            for item in extracted
        ):
            return self._input_error(
                "OCR medication records must remain marked for user confirmation."
            )

        ocr_names = [
            self._normalize_name(item["name"])
            for item in extracted
            if isinstance(item.get("name"), str) and item["name"].strip()
        ]
        if len(ocr_names) != len(set(ocr_names)):
            return self._result(
                "partial",
                medications=[
                    {
                        "original_name": item.get("name"),
                        "identity_status": "awaiting_user_confirmation",
                        "normalized_name": None,
                        "rxcui": None,
                        "candidates": [],
                        "safety_information": None,
                        "ocr_data": item,
                    }
                    for item in extracted
                ],
                warnings=[
                    "L'OCR a produit des noms répétés qui ne peuvent pas être "
                    "distingués automatiquement; confirmez chaque entrée."
                ],
                interaction_analysis=self._no_evidence_analysis(
                    [item.get("name", "") for item in extracted]
                ),
                errors=[
                    self._error(
                        "ocr",
                        "ambiguous_ocr_records",
                        "Duplicate OCR names cannot be mapped to confirmations safely.",
                    )
                ],
                requires_user_confirmation=True,
                source=["Gemini Vision OCR"],
            )

        if confirmed_medications is None:
            return self._result(
                "partial",
                medications=[
                    {
                        "original_name": item.get("name"),
                        "identity_status": "awaiting_user_confirmation",
                        "normalized_name": None,
                        "rxcui": None,
                        "candidates": [],
                        "safety_information": None,
                        "ocr_data": item,
                    }
                    for item in extracted
                ],
                warnings=[
                    "Aucune analyse RxNorm ou OpenFDA n'a été lancée : confirmez "
                    "l'identité et le dosage de chaque médicament extrait."
                ],
                interaction_analysis=self._no_evidence_analysis(
                    [item.get("name", "") for item in extracted]
                ),
                errors=[],
                requires_user_confirmation=True,
                source=["Gemini Vision OCR"],
            )

        if not isinstance(confirmed_medications, list):
            return self._input_error("Confirmed medications must be a list.")

        extracted_by_name = {
            self._normalize_name(item["name"]): item
            for item in extracted
            if isinstance(item, dict)
            and isinstance(item.get("name"), str)
            and item["name"].strip()
        }
        confirmed_names: list[str] = []
        confirmed_identities: list[dict[str, Any]] = []
        confirmed_data: dict[str, dict[str, Any]] = {}
        errors: list[dict[str, Any]] = []
        for confirmation in confirmed_medications:
            if not isinstance(confirmation, dict):
                errors.append(
                    self._error(
                        "user_confirmation",
                        "invalid_confirmation",
                        "Each OCR confirmation must be a dictionary.",
                    )
                )
                continue
            ocr_name = confirmation.get("ocr_name")
            name = confirmation.get("name")
            dosage_confirmed = confirmation.get("dosage_confirmed")
            if (
                not isinstance(ocr_name, str)
                or self._normalize_name(ocr_name) not in extracted_by_name
                or not isinstance(name, str)
                or not name.strip()
                or confirmation.get("identity_confirmed") is not True
                or dosage_confirmed is not True
                or "dosage" not in confirmation
                or (
                    confirmation["dosage"] is not None
                    and (
                        not isinstance(confirmation["dosage"], str)
                        or not confirmation["dosage"].strip()
                    )
                )
            ):
                errors.append(
                    self._error(
                        "user_confirmation",
                        "incomplete_confirmation",
                        "Confirm the extracted identity and dosage before analysis.",
                        medication=name if isinstance(name, str) else ocr_name,
                    )
                )
                continue
            normalized_name = self._normalize_name(name)
            if normalized_name in confirmed_data:
                errors.append(
                    self._error(
                        "user_confirmation",
                        "duplicate_confirmation",
                        "The same medication was confirmed more than once.",
                        medication=name,
                    )
                )
                continue
            confirmed_names.append(name.strip())
            confirmed_data[normalized_name] = {
                "ocr_data": extracted_by_name[self._normalize_name(ocr_name)],
                "confirmed_dosage": confirmation["dosage"],
            }
            if (
                isinstance(confirmation.get("rxcui"), str)
                and confirmation["rxcui"].strip()
                and isinstance(confirmation.get("normalized_name"), str)
                and confirmation["normalized_name"].strip()
            ):
                confirmed_identities.append(
                    {
                        "original_name": name.strip(),
                        "name": confirmation["normalized_name"].strip(),
                        "rxcui": confirmation["rxcui"].strip(),
                    }
                )

        if not confirmed_names:
            return self._result(
                "partial",
                medications=[],
                warnings=[
                    "Aucune analyse n'a été lancée pour les médicaments non "
                    "confirmés."
                ],
                interaction_analysis=self._no_evidence_analysis([]),
                errors=errors,
                requires_user_confirmation=True,
                source=["Gemini Vision OCR"],
            )

        result = self.analyze_interactions(
            confirmed_names,
            foods=foods,
            user_confirmed=True,
            confirmed_identities=(
                confirmed_identities
                if len(confirmed_identities) == len(confirmed_names)
                else None
            ),
            verified_interaction_evidence=verified_interaction_evidence,
        )
        result["errors"] = errors + result["errors"]
        confirmed_ocr_names = {
            self._normalize_name(confirmation["ocr_data"]["name"])
            for confirmation in confirmed_data.values()
        }
        pending_ocr_items = [
            item
            for item in extracted
            if self._normalize_name(item["name"]) not in confirmed_ocr_names
        ]
        for medication in result["medications"]:
            confirmation = confirmed_data.get(
                self._normalize_name(medication["original_name"])
            )
            if confirmation is not None:
                medication["confirmed_dosage"] = confirmation["confirmed_dosage"]
                medication["ocr_data"] = confirmation["ocr_data"]
        for item in pending_ocr_items:
            result["medications"].append(
                {
                    "original_name": item["name"],
                    "identity_status": "awaiting_user_confirmation",
                    "normalized_name": None,
                    "rxcui": None,
                    "candidates": [],
                    "safety_information": None,
                    "ocr_data": item,
                }
            )
        if pending_ocr_items:
            result["requires_user_confirmation"] = True
            result["warnings"].append(
                "Certains médicaments extraits restent en attente de confirmation."
            )
            result["status"] = "partial"
        if errors and result["status"] == "success":
            result["status"] = "partial"
        if "Gemini Vision OCR" not in result["source"]:
            result["source"].insert(0, "Gemini Vision OCR")
        return result

    def _identify_and_enrich(
        self,
        original_name: str,
        errors: list[dict[str, Any]],
        warnings: list[dict[str, Any]],
        *,
        confirmed_identity: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Resolve one input medication and collect its OpenFDA label data."""
        medication: dict[str, Any] = {
            "original_name": original_name,
            "identity_status": "error",
            "normalized_name": None,
            "rxcui": None,
            "candidates": [],
            "safety_information": None,
            "active_ingredients": [],
            "composition_status": "pending",
        }
        try:
            identity = self.rxnorm_service.normalize_drug_name(original_name)
        except InvalidDrugNameError:
            medication["identity_status"] = "invalid_input"
            errors.append(
                self._error(
                    "rxnorm",
                    "invalid_input",
                    "RxNorm requires a non-empty medication name.",
                    medication=original_name,
                )
            )
            return medication
        except RxNormNetworkError:
            errors.append(
                self._error(
                    "rxnorm",
                    "network_error",
                    "Could not connect to RxNorm.",
                    medication=original_name,
                )
            )
            return medication
        except RxNormAPIError:
            errors.append(
                self._error(
                    "rxnorm",
                    "api_error",
                    "RxNorm returned an API or response error.",
                    medication=original_name,
                )
            )
            return medication
        except RxNormServiceError:
            errors.append(
                self._error(
                    "rxnorm",
                    "service_error",
                    "RxNorm could not identify this medication.",
                    medication=original_name,
                )
            )
            return medication
        except Exception as exc:
            code = self._service_exception_code(exc)
            errors.append(
                self._error(
                    "rxnorm",
                    code,
                    self._service_exception_message(exc),
                    medication=original_name,
                    error_type=type(exc).__name__,
                )
            )
            return medication

        if not isinstance(identity, dict):
            errors.append(
                self._error(
                    "rxnorm",
                    "invalid_response",
                    "RxNorm returned an unexpected identity format.",
                    medication=original_name,
                )
            )
            return medication

        identity_status = identity.get("status")
        if identity_status == "not_found":
            medication["identity_status"] = "not_found"
            errors.append(
                self._error(
                    "rxnorm",
                    "drug_not_found",
                    "RxNorm did not find this medication.",
                    medication=original_name,
                )
            )
            return medication
        if identity_status == "ambiguous" and confirmed_identity is not None:
            candidates = identity.get("matches")
            matches = candidates if isinstance(candidates, list) else []
            selected_rxcui = confirmed_identity.get("rxcui")
            selected_name = confirmed_identity.get("name")
            selected_match = (
                next(
                    (
                        candidate
                        for candidate in candidates
                        if isinstance(candidate, dict)
                        and candidate.get("rxcui") == selected_rxcui
                        and self._normalize_name(candidate.get("name", ""))
                        == self._normalize_name(selected_name)
                    ),
                    None,
                )
                if isinstance(candidates, list)
                and isinstance(selected_rxcui, str)
                and isinstance(selected_name, str)
                else None
            )
            if selected_match is None:
                medication["identity_status"] = "ambiguous"
                medication["candidates"] = (
                    candidates if isinstance(candidates, list) else []
                )
                errors.append(
                    self._error(
                        "user_confirmation",
                        "unconfirmed_identity",
                        "The selected RxNorm identity does not match the returned candidates.",
                        medication=original_name,
                    )
                )
                return medication
            identity = selected_match
        elif identity_status == "ambiguous":
            medication["identity_status"] = "ambiguous"
            matches = identity.get("matches")
            medication["candidates"] = matches if isinstance(matches, list) else []
            errors.append(
                self._error(
                    "rxnorm",
                    "ambiguous_result",
                    "RxNorm returned multiple possible medications; none was selected.",
                    medication=original_name,
                )
            )
            return medication
        elif confirmed_identity is not None:
            selected_rxcui = confirmed_identity.get("rxcui")
            selected_name = confirmed_identity.get("name")
            if (
                identity_status != "matched"
                or not isinstance(selected_rxcui, str)
                or not isinstance(selected_name, str)
                or identity.get("rxcui") != selected_rxcui
                or self._normalize_name(identity.get("name", ""))
                != self._normalize_name(selected_name)
            ):
                medication["identity_status"] = "ambiguous"
                medication["candidates"] = (
                    [identity] if identity_status == "matched" else []
                )
                errors.append(
                    self._error(
                        "user_confirmation",
                        "unconfirmed_identity",
                        "The selected RxNorm identity does not match the returned identity.",
                        medication=original_name,
                    )
                )
                return medication
        elif identity_status != "matched":
            medication["identity_status"] = "invalid_response"
            errors.append(
                self._error(
                    "rxnorm",
                    "invalid_response",
                    "RxNorm returned an incomplete identity.",
                    medication=original_name,
                )
            )
            return medication

        if (
            not isinstance(identity.get("name"), str)
            or not identity["name"].strip()
            or not isinstance(identity.get("rxcui"), str)
            or not identity["rxcui"].strip()
        ):
            medication["identity_status"] = "invalid_response"
            errors.append(
                self._error(
                    "rxnorm",
                    "invalid_response",
                    "RxNorm returned an incomplete identity.",
                    medication=original_name,
                )
            )
            return medication

        medication["identity_status"] = "matched"
        medication["normalized_name"] = identity["name"]
        medication["rxcui"] = identity["rxcui"]
        try:
            ingredients = self.rxnorm_service.get_active_ingredients(
                identity["rxcui"]
            )
        except Exception as exc:
            medication["composition_status"] = "unavailable"
            errors.append(
                self._error(
                    "rxnorm",
                    self._service_exception_code(exc),
                    "RxNorm could not retrieve the active ingredients.",
                    medication=original_name,
                    error_type=type(exc).__name__,
                )
            )
        else:
            if isinstance(ingredients, list):
                medication["active_ingredients"] = list(
                    dict.fromkeys(
                        ingredient.strip().casefold()
                        for ingredient in ingredients
                        if isinstance(ingredient, str) and ingredient.strip()
                    )
                )
            medication["composition_status"] = (
                "confirmed" if medication["active_ingredients"] else "unavailable"
            )
            medication["display_name"] = self._readable_product_name(
                medication.get("normalized_name") or original_name,
                medication["active_ingredients"],
            )
            if not medication["active_ingredients"]:
                errors.append(
                    self._error(
                        "rxnorm",
                        "ingredients_not_found",
                        "RxNorm returned no active ingredients for this medication.",
                        medication=original_name,
                    )
                )
        try:
            safety = self.openfda_service.get_drug_information(identity["name"])
        except Exception as exc:
            errors.append(
                self._error(
                    "openfda",
                    self._service_exception_code(exc),
                    self._service_exception_message(exc),
                    medication=original_name,
                    error_type=type(exc).__name__,
                )
            )
            return medication

        if not isinstance(safety, dict):
            errors.append(
                self._error(
                    "openfda",
                    "invalid_response",
                    "OpenFDA returned an unexpected information format.",
                    medication=original_name,
                )
            )
            return medication
        medication["safety_information"] = safety
        safety_status = safety.get("status")
        if safety_status == "error":
            error_detail = safety.get("error")
            error_code = (
                error_detail.get("code", "api_error")
                if isinstance(error_detail, dict)
                else "api_error"
            )
            errors.append(
                self._error(
                    "openfda",
                    error_code,
                    "OpenFDA could not retrieve label information.",
                    medication=original_name,
                )
            )
        elif safety_status == "not_found":
            warnings.append(
                {
                    "medication": original_name,
                    "code": "label_not_found",
                    "message": (
                        "OpenFDA found no label for this medication; this does "
                        "not establish that it has no risks."
                    ),
                }
            )
        elif safety_status not in ("success", "partial"):
            errors.append(
                self._error(
                    "openfda",
                    "invalid_response",
                    "OpenFDA returned an unknown status.",
                    medication=original_name,
                )
            )
        if safety_status == "partial":
            warnings.append(
                {
                    "medication": original_name,
                    "code": "incomplete_label_data",
                    "message": (
                        "OpenFDA label sections are incomplete; missing sections "
                        "are not evidence of no risk."
                    ),
                }
            )
        return medication

    def _analyze_pairs(
        self,
        medications: list[dict[str, Any]],
        foods: list[str],
        evidence: list[dict[str, Any]],
        errors: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Analyze every active-ingredient pair using Cloud evidence."""
        matched_medications = [
            medication
            for medication in medications
            if medication["identity_status"] == "matched"
        ]
        pairs: list[dict[str, Any]] = []
        findings: list[dict[str, Any]] = []
        unsupported_pairs: list[dict[str, str]] = []
        for ingredient_pair in self._ingredient_pair_specs(matched_medications):
            pair = self._analyze_ingredient_pair(
                ingredient_pair,
                evidence,
                errors,
            )
            pairs.append(pair)
            if pair["status"] == "insufficient_data":
                unsupported_pairs.append(
                    {
                        "first": pair["first_active_ingredient"],
                        "second": pair["second_active_ingredient"],
                    }
                )
            gemini_finding = pair.pop("gemini_finding", None)
            if gemini_finding is not None:
                findings.append(gemini_finding)

        covered_product_pairs = {
            frozenset(
                (
                    pair["drug_a"],
                    pair["drug_b"],
                )
            )
            for pair in pairs
        }
        for left, right in combinations(matched_medications, 2):
            product_pair = frozenset(
                (left["normalized_name"], right["normalized_name"])
            )
            if product_pair in covered_product_pairs:
                continue
            pair = self._insufficient_pair(
                left["normalized_name"],
                right["normalized_name"],
                "Principes actifs non disponibles",
                "Principes actifs non disponibles",
                [
                    "La composition complète des produits n'a pas pu être "
                    "établie par RxNorm."
                ],
                sources_consulted=["RxNorm"],
            )
            pairs.append(pair)
            unsupported_pairs.append(
                {
                    "first": left["normalized_name"],
                    "second": right["normalized_name"],
                }
            )

        for medication in matched_medications:
            for food in foods:
                pairs.append(
                    {
                        "drug_a": medication["normalized_name"],
                        "drug_b": food,
                        "active_ingredients": medication["active_ingredients"],
                        "status": "insufficient_data",
                        "conclusion": "Données insuffisantes",
                        "severity": None,
                        "description": (
                            "Aucune preuve Cloud pair-à-pair n'est disponible "
                            "pour cette association médicament-aliment."
                        ),
                        "mechanism": None,
                        "recommendations": [],
                        "evidence": [],
                        "missing_data": [
                            "Une source médicale documentant l'association "
                            "médicament-aliment."
                        ],
                        "sources_consulted": [],
                    }
                )

        statuses = {pair["status"] for pair in pairs}
        if not pairs:
            status = "insufficient_data"
            conclusion = "Données insuffisantes"
        elif "interaction_found" in statuses:
            status = "interaction_found"
            conclusion = "Risque d'interaction identifié"
        else:
            status = "insufficient_data"
            conclusion = "Données insuffisantes"

        return {
            "status": status,
            "conclusion": conclusion,
            "pairs": pairs,
            "findings": findings,
            "unsupported_pairs": unsupported_pairs,
            "message": (
                "Les données disponibles ne permettent pas de conclure pour "
                "certaines associations. L'absence de données ne prouve pas "
                "l'absence d'interaction."
                if status == "insufficient_data"
                else "Une interaction documentée a été identifiée."
            ),
            "is_exhaustive": False,
        }

    _FRENCH_INGREDIENT_NAMES: dict[str, str] = {
        "aspirin": "Aspirine",
        "acetylsalicylic acid": "Aspirine",
        "ibuprofen": "Ibuprofène",
        "famotidine": "Famotidine",
        "codeine": "Codéine",
        "codeine phosphate": "Codéine",
        "acetaminophen": "Paracétamol",
        "paracetamol": "Paracétamol",
        "caffeine": "Caféine",
        "diphenhydramine": "Diphénhydramine",
        "doxylamine": "Doxylamine",
        "chlorpheniramine": "Chlorphéniramine",
        "promethazine": "Prométhazine",
        "warfarin": "Warfarine",
        "naproxen": "Naproxène",
        "diclofenac": "Diclofénac",
        "ketoprofen": "Kétoprofène",
        "omeprazole": "Oméprazole",
        "amoxicillin": "Amoxicilline",
        "metformin": "Metformine",
    }

    _NSAID_INGREDIENTS = {
        "ibuprofen",
        "naproxen",
        "diclofenac",
        "ketoprofen",
        "meloxicam",
        "celecoxib",
        "indomethacin",
        "ketorolac",
        "piroxicam",
    }

    _ANTICOAGULANT_INGREDIENTS = {
        "warfarin",
        "apixaban",
        "rivaroxaban",
        "dabigatran",
        "edoxaban",
    }

    _OPIOID_INGREDIENTS = {
        "codeine",
        "codeine phosphate",
        "tramadol",
        "morphine",
        "oxycodone",
        "hydrocodone",
        "fentanyl",
    }

    @classmethod
    def _readable_ingredient(cls, ingredient: str) -> str:
        """Return a readable French ingredient name without salt noise."""
        cleaned = " ".join(ingredient.strip().casefold().split())
        if cleaned in cls._FRENCH_INGREDIENT_NAMES:
            return cls._FRENCH_INGREDIENT_NAMES[cleaned]
        for salt in (" phosphate", " hydrochloride", " hcl", " sodium", " sulfate", " maleate", " tartrate"):
            if cleaned.endswith(salt):
                base = cleaned[: -len(salt)].strip()
                if base in cls._FRENCH_INGREDIENT_NAMES:
                    return cls._FRENCH_INGREDIENT_NAMES[base]
                return base.capitalize()
        return cleaned.capitalize() if cleaned else ""

    @classmethod
    def _readable_product_name(
        cls,
        raw_name: str,
        active_ingredients: list[str] | None = None,
    ) -> str:
        """Format a readable product name without RxNorm pack braces, dosage, or noise."""
        text = " ".join(raw_name.strip().split())
        if not text:
            return ""
        # Handle RxNorm Pack names or [Brand] suffixes
        brands = [
            b.strip()
            for b in re.findall(r"\[([^\]]+)\]", text)
            if b.strip() and not b.strip().casefold().startswith("pack")
        ]
        if brands:
            brand = brands[-1]
            if active_ingredients:
                ing_list = ", ".join(
                    cls._readable_ingredient(ing).casefold()
                    for ing in active_ingredients
                )
                return f"{brand} ({ing_list})"
            return brand
        lowered = text.casefold()
        form_suffix = ""
        if "tablet" in lowered or "comprimé" in lowered:
            form_suffix = " (comprimé)"
        elif "capsule" in lowered or "gélule" in lowered:
            form_suffix = " (gélule)"
        if active_ingredients:
            joined = " + ".join(
                cls._readable_ingredient(ing) for ing in active_ingredients
            )
            return f"{joined}{form_suffix}"
        stripped = re.sub(r"[{}]", "", text)
        stripped = re.sub(
            r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|iu|%)\b",
            "",
            stripped,
            flags=re.IGNORECASE,
        )
        stripped = re.sub(
            r"\b(?:oral|tablet|capsule|caplet|solution|suspension|extended release|chewable|pack)\b",
            "",
            stripped,
            flags=re.IGNORECASE,
        )
        stripped = re.sub(r"\s*/\s*", " + ", stripped)
        stripped = " ".join(stripped.split()).strip(" +-/")
        return f"{stripped}{form_suffix}" if stripped else text

    @staticmethod
    def _ingredient_pair_specs(
        medications: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Build deduplicated cross-product active-ingredient pairs (never intra-product)."""
        ingredient_products: dict[str, list[dict[str, Any]]] = {}
        for medication in medications:
            for ingredient in medication["active_ingredients"]:
                ingredient_products.setdefault(ingredient, []).append(medication)

        specs: list[dict[str, Any]] = []
        ingredients = list(ingredient_products)
        for first, second in combinations(ingredients, 2):
            first_products = ingredient_products[first]
            second_products = ingredient_products[second]
            first_names = {m["normalized_name"] for m in first_products}
            second_names = {m["normalized_name"] for m in second_products}
            # Skip pairs that only co-occur within the same product(s)
            shared = first_names & second_names
            if shared and (first_names <= second_names or second_names <= first_names):
                continue
            specs.append(
                {
                    "first_active_ingredient": first,
                    "second_active_ingredient": second,
                    "first_products": first_products,
                    "second_products": second_products,
                    "drug_a": first_products[0]["normalized_name"],
                    "drug_b": second_products[0]["normalized_name"],
                }
            )
        return specs

    def _analyze_ingredient_pair(
        self,
        pair_spec: dict[str, Any],
        supplied_evidence: list[dict[str, Any]],
        errors: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Combine validated Cloud evidence for one active-ingredient pair."""
        first_ingredient = pair_spec["first_active_ingredient"]
        second_ingredient = pair_spec["second_active_ingredient"]
        first_products = pair_spec["first_products"]
        second_products = pair_spec["second_products"]
        (
            openfda_evidence,
            openfda_available,
            openfda_diagnostics,
            openfda_discarded,
        ) = self._openfda_ingredient_evidence(
            first_products,
            second_products,
            first_ingredient,
            second_ingredient,
            errors,
        )
        supplied_pair_evidence = self._evidence_for_pair(
            supplied_evidence,
            [
                alias
                for medication in first_products
                for alias in (
                    medication["original_name"],
                    medication["normalized_name"],
                    first_ingredient,
                )
            ],
            [
                alias
                for medication in second_products
                for alias in (
                    medication["original_name"],
                    medication["normalized_name"],
                    second_ingredient,
                )
            ],
        )

        evidence: list[dict[str, Any]] = []
        sources_consulted: list[str] = []
        sources_consulted.append("OpenFDA")
        if supplied_pair_evidence:
            evidence.extend(supplied_pair_evidence)
            for item in supplied_pair_evidence:
                source = item.get("source")
                if isinstance(source, str) and source.strip():
                    sources_consulted.append(source.strip())
                elif isinstance(source, dict):
                    source_name = source.get("name")
                    if isinstance(source_name, str) and source_name.strip():
                        sources_consulted.append(source_name.strip())

        evidence.extend(openfda_evidence)
        discarded_evidence = list(openfda_discarded)

        # For OpenFDA À VÉRIFIER (no sourced rule and no structured severity), require both ingredients/classes in same sentence
        if openfda_evidence and self._source_severity(evidence) is None:
            matched_rule = match_interaction_rule(
                first_ingredient, second_ingredient, evidence
            )
            if matched_rule is None:
                filtered_evidence: list[dict[str, Any]] = list(supplied_pair_evidence)
                for item in openfda_evidence:
                    text = item.get("text", "") if isinstance(item, dict) else ""
                    if self._sentence_mentions_both(
                        text, first_ingredient, second_ingredient
                    ):
                        filtered_evidence.append(item)
                    else:
                        ref = item.get("reference") if isinstance(item.get("reference"), dict) else {}
                        discarded_evidence.append(
                            {
                                "reason": "unverified_excerpt_missing_both_ingredients",
                                "set_id": str(ref.get("set_id") or ref.get("id") or "inconnu"),
                                "product": str(item.get("product") or ""),
                                "section": str(ref.get("section") or "inconnue"),
                                "attributed_ingredients": [first_ingredient, second_ingredient],
                                "excerpt": text[:400],
                            }
                        )
                evidence = filtered_evidence

        openfda_found = bool(evidence) and bool(openfda_evidence)
        supplied_found = bool(evidence) and bool(supplied_pair_evidence)
        if evidence:
            pair = self._interaction_found_pair(
                pair_spec["drug_a"],
                pair_spec["drug_b"],
                first_ingredient,
                second_ingredient,
                evidence,
                sources_consulted,
                openfda_diagnostics,
                first_products=first_products,
                second_products=second_products,
            )
        else:
            missing_data = [
                "Une preuve Cloud explicite et vérifiable pour cette paire."
            ]
            if not openfda_available:
                missing_data.append(
                    "Les notices OpenFDA des deux produits ou une preuve externe "
                    "avec provenance et référence."
                )
            pair = self._insufficient_pair(
                pair_spec["drug_a"],
                pair_spec["drug_b"],
                first_ingredient,
                second_ingredient,
                missing_data,
                evidence=[],
                sources_consulted=sources_consulted,
                source_diagnostics=openfda_diagnostics,
                first_products=first_products,
                second_products=second_products,
            )

        pair["discarded_evidence"] = discarded_evidence

        pair["sources_used"] = [
            source
            for source in sources_consulted
            if source == "OpenFDA"
            and openfda_found
            or source != "OpenFDA"
        ]
        gemini_finding = (
            self._gemini_pair_finding(pair, errors)
            if evidence
            else None
        )
        pair["gemini_finding"] = gemini_finding
        if evidence:
            self._apply_french_explanation_and_questions(pair, gemini_finding)
        return pair

    def _openfda_ingredient_evidence(
        self,
        first_products: list[dict[str, Any]],
        second_products: list[dict[str, Any]],
        first_ingredient: str,
        second_ingredient: str,
        errors: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], bool, list[dict[str, Any]], list[dict[str, Any]]]:
        """Return deduplicated explicit evidence and discarded candidates from labels."""
        evidence: list[dict[str, Any]] = []
        diagnostics: list[dict[str, Any]] = []
        discarded: list[dict[str, Any]] = []
        available = False
        seen_evidence_keys: set[tuple[str, str]] = set()
        directional_queries: list[tuple[dict[str, Any], str, str]] = []
        seen_med_dirs: set[tuple[str, str, str]] = set()
        for medication in first_products:
            key = (medication["normalized_name"], first_ingredient, second_ingredient)
            if key not in seen_med_dirs:
                seen_med_dirs.add(key)
                directional_queries.append((medication, first_ingredient, second_ingredient))
        for medication in second_products:
            key = (medication["normalized_name"], second_ingredient, first_ingredient)
            if key not in seen_med_dirs:
                seen_med_dirs.add(key)
                directional_queries.append((medication, second_ingredient, first_ingredient))

        for medication, active_ing, other_ing in directional_queries:
            try:
                result = self.openfda_service.find_pair_evidence(
                    medication["normalized_name"],
                    active_ing,
                    other_ing,
                )
            except Exception as exc:
                errors.append(
                    self._error(
                        "openfda",
                        self._service_exception_code(exc),
                        "OpenFDA pair evidence could not be retrieved.",
                        medication=medication["original_name"],
                        error_type=type(exc).__name__,
                    )
                )
                continue
            if not isinstance(result, dict):
                errors.append(
                    self._error(
                        "openfda",
                        "invalid_response",
                        "OpenFDA returned an invalid pair-evidence response.",
                        medication=medication["original_name"],
                    )
                )
                continue
            diagnostic = result.get("diagnostic")
            if isinstance(diagnostic, dict):
                diagnostics.append(diagnostic)
            if result.get("status") in ("success", "partial"):
                available = True
            elif result.get("status") == "error":
                detail = result.get("error")
                errors.append(
                    self._error(
                        "openfda",
                        detail.get("code", "api_error")
                        if isinstance(detail, dict)
                        else "api_error",
                        "OpenFDA could not retrieve pair evidence.",
                        medication=medication["original_name"],
                    )
                )
            for disc in result.get("discarded", []):
                if isinstance(disc, dict):
                    discarded.append(disc)
            for item in result.get("evidence", []):
                if not isinstance(item, dict):
                    continue
                text = item.get("text")
                reference = item.get("source")
                if (
                    not isinstance(text, str)
                    or not text.strip()
                    or not self._valid_reference(reference)
                ):
                    continue
                ref_id = ""
                ref_section = ""
                if isinstance(reference, dict):
                    ref_id = str(
                        reference.get("set_id")
                        or reference.get("id")
                        or reference.get("url")
                        or ""
                    )
                    ref_section = str(reference.get("section") or "")
                elif isinstance(reference, str):
                    ref_id = reference.strip()
                dedup_key = (ref_id, ref_section)
                if ref_id and dedup_key in seen_evidence_keys:
                    continue
                if ref_id:
                    seen_evidence_keys.add(dedup_key)
                cleaned_text = text.strip()
                if len(cleaned_text) > 400:
                    cleaned_text = cleaned_text[:397].rstrip() + "..."
                evidence.append(
                    {
                        "source": "OpenFDA",
                        "reference": reference,
                        "text": cleaned_text,
                        "product": item.get("product"),
                        "active_ingredients": [
                            first_ingredient,
                            second_ingredient,
                        ],
                    }
                )
        return evidence, available, diagnostics, discarded

    def _interaction_found_pair(
        self,
        left_name: str,
        right_name: str,
        first_ingredient: str,
        second_ingredient: str,
        evidence: list[dict[str, Any]],
        sources_consulted: list[str],
        source_diagnostics: list[dict[str, Any]],
        *,
        first_products: list[dict[str, Any]] | None = None,
        second_products: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Build a documented-interaction result with sourced class-based severity only."""
        source_sev = self._source_severity(evidence)
        rule = match_interaction_rule(first_ingredient, second_ingredient, evidence)
        severity = source_sev if source_sev is not None else (rule.severity if rule else None)
        category = rule.rule_id if rule else "generic_label_mention"
        readable_a = self._readable_ingredient(first_ingredient) or left_name
        readable_b = self._readable_ingredient(second_ingredient) or right_name
        display_a = self._readable_product_name(
            left_name,
            first_products[0].get("active_ingredients") if first_products else None,
        )
        display_b = self._readable_product_name(
            right_name,
            second_products[0].get("active_ingredients") if second_products else None,
        )
        default_questions = (
            [
                q.format(name_a=readable_a, name_b=readable_b)
                for q in rule.questions_template
            ]
            if rule is not None
            else self._default_pair_questions(readable_a, readable_b, category)
        )
        return {
            "drug_a": left_name,
            "drug_b": right_name,
            "display_drug_a": display_a,
            "display_drug_b": display_b,
            "title": f"{readable_a} + {readable_b}",
            "first_active_ingredient": first_ingredient,
            "second_active_ingredient": second_ingredient,
            "active_ingredients": [first_ingredient, second_ingredient],
            "status": "interaction_found",
            "conclusion": "Risque d'interaction identifié"
            if severity is not None
            else "Interaction mentionnée dans la notice officielle",
            "severity": severity,
            "rule_id": rule.rule_id if rule is not None else None,
            "rule_reference": rule.reference if rule is not None else None,
            "category": category,
            "description": (
                rule.explanation_template.format(name_a=readable_a, name_b=readable_b)
                if rule is not None
                else "Interaction mentionnée dans la notice officielle."
            ),
            "mechanism": self._source_mechanism(evidence),
            "recommendations": self._source_recommendations(evidence),
            "pharmacist_questions": default_questions,
            "evidence": evidence,
            "missing_data": [],
            "sources_consulted": list(dict.fromkeys(sources_consulted)),
            "source_diagnostics": source_diagnostics,
        }

    @classmethod
    def _insufficient_pair(
        cls,
        left_name: str,
        right_name: str,
        first_ingredient: str,
        second_ingredient: str,
        missing_data: list[str],
        *,
        evidence: list[dict[str, Any]] | None = None,
        sources_consulted: list[str] | None = None,
        source_diagnostics: list[dict[str, Any]] | None = None,
        first_products: list[dict[str, Any]] | None = None,
        second_products: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Build an explicit insufficient-data result."""
        readable_a = cls._readable_ingredient(first_ingredient) or left_name
        readable_b = cls._readable_ingredient(second_ingredient) or right_name
        display_a = cls._readable_product_name(
            left_name,
            first_products[0].get("active_ingredients") if first_products else None,
        )
        display_b = cls._readable_product_name(
            right_name,
            second_products[0].get("active_ingredients") if second_products else None,
        )
        return {
            "drug_a": left_name,
            "drug_b": right_name,
            "display_drug_a": display_a,
            "display_drug_b": display_b,
            "title": f"{readable_a} + {readable_b}",
            "first_active_ingredient": first_ingredient,
            "second_active_ingredient": second_ingredient,
            "active_ingredients": [first_ingredient, second_ingredient],
            "status": "insufficient_data",
            "conclusion": "Données insuffisantes",
            "severity": None,
            "description": (
                "Les données disponibles ne permettent pas de conclure."
            ),
            "mechanism": None,
            "recommendations": [],
            "pharmacist_questions": [],
            "evidence": evidence or [],
            "missing_data": missing_data,
            "sources_consulted": list(dict.fromkeys(sources_consulted or [])),
            "source_diagnostics": source_diagnostics or [],
        }

    def _gemini_pair_finding(
        self,
        pair: dict[str, Any],
        errors: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        """Ask Gemini to explain only the short verified excerpt in French."""
        short_evidence = [
            {
                "source": item.get("source"),
                "reference": item.get("reference"),
                "text": item.get("text", "")[:400],
            }
            for item in pair.get("evidence", [])
            if isinstance(item, dict) and isinstance(item.get("text"), str) and item.get("text").strip()
        ]
        interaction_data = {
            "first_drug": pair.get("display_drug_a") or pair["drug_a"],
            "second_drug_or_food": pair.get("display_drug_b") or pair["drug_b"],
            "active_ingredients": pair["active_ingredients"],
            "status": pair["status"],
            "documented_interaction": short_evidence,
            "sources": [
                evidence["source"]
                for evidence in short_evidence
                if evidence.get("source") is not None
            ]
            or pair["sources_consulted"],
        }
        if pair["severity"] is not None:
            interaction_data["severity"] = pair["severity"]
        if pair["recommendations"]:
            interaction_data["recommendations"] = pair["recommendations"]
        try:
            explanation = self.gemini_service.explain_interaction(interaction_data)
        except Exception as exc:
            errors.append(
                self._error(
                    "gemini",
                    self._service_exception_code(exc),
                    self._service_exception_message(exc),
                    medication=f"{pair['drug_a']} / {pair['drug_b']}",
                    error_type=type(exc).__name__,
                )
            )
            return {
                "participants": [pair["drug_a"], pair["drug_b"]],
                "status": "error",
                "evidence": pair["evidence"],
                "explanation": None,
            }
        if not isinstance(explanation, dict):
            errors.append(
                self._error(
                    "gemini",
                    "invalid_response",
                    "Gemini returned an unexpected explanation format.",
                    medication=f"{pair['drug_a']} / {pair['drug_b']}",
                )
            )
            return None
        explanation_status = explanation.get("status")
        if explanation_status not in ("success", "partial", "error"):
            explanation_status = "error"
            errors.append(
                self._error(
                    "gemini",
                    "invalid_response",
                    "Gemini returned an unknown status.",
                    medication=f"{pair['drug_a']} / {pair['drug_b']}",
                )
            )
        if explanation_status == "error":
            detail = explanation.get("error")
            errors.append(
                self._error(
                    "gemini",
                    detail.get("code", "api_error")
                    if isinstance(detail, dict)
                    else "api_error",
                    "Gemini could not explain the supplied source evidence.",
                    medication=f"{pair['drug_a']} / {pair['drug_b']}",
                )
            )
        return {
            "participants": [pair["drug_a"], pair["drug_b"]],
            "status": explanation_status,
            "evidence": pair["evidence"],
            "explanation": (
                explanation.get("data")
                if explanation_status != "error"
                else None
            ),
            "source": explanation.get("source"),
        }

    @classmethod
    def _sourced_rule_severity(
        cls,
        first_ingredient: str,
        second_ingredient: str,
        evidence: list[dict[str, Any]],
    ) -> tuple[str | None, str]:
        """Apply explicit sourced severity rules only when the excerpt confirms them."""
        pair_set = {
            " ".join(first_ingredient.casefold().split()),
            " ".join(second_ingredient.casefold().split()),
        }
        combined_text = " ".join(
            item.get("text", "").casefold()
            for item in evidence
            if isinstance(item, dict) and isinstance(item.get("text"), str)
        )
        # Rule 1: NSAID + aspirin -> YELLOW (moderate) when excerpt confirms GI bleeding or cardioprotective loss
        if (pair_set & cls._NSAID_INGREDIENTS) and (
            pair_set & {"aspirin", "acetylsalicylic acid"}
        ):
            if any(
                token in combined_text
                for token in (
                    "bleeding",
                    "gastrointestinal",
                    "gi events",
                    "ulcer",
                    "heart attack",
                    "stroke",
                    "decrease this benefit",
                )
            ):
                return "moderate", "nsaid_aspirin_bleeding"

        # Rule 2: Anticoagulant + NSAID or aspirin -> RED (severe) when excerpt confirms bleeding
        if (pair_set & cls._ANTICOAGULANT_INGREDIENTS) and (
            (pair_set & cls._NSAID_INGREDIENTS)
            or (pair_set & {"aspirin", "acetylsalicylic acid"})
        ):
            if any(
                token in combined_text
                for token in ("bleeding", "hemorrhage", "inr", "anticoagulant")
            ):
                return "severe", "anticoagulant_bleeding"

        # Rule 3: Opioid + sedative/benzodiazepine -> RED (severe) when excerpt confirms CNS/respiratory depression
        if pair_set & cls._OPIOID_INGREDIENTS:
            if any(
                token in combined_text
                for token in ("respiratory depression", "sedation", "coma", "fatal")
            ):
                return "severe", "cns_depression"

        return None, "generic_label_mention"

    @staticmethod
    def _default_pair_questions(
        name_a: str,
        name_b: str,
        category: str,
    ) -> list[str]:
        """Return 2 pair-specific French questions for the pharmacist or doctor."""
        if category == "nsaid_aspirin_bleeding":
            return [
                f"Puis-je prendre {name_a} et {name_b} le même jour ?",
                "Dois-je les espacer ou choisir un autre antidouleur ?",
            ]
        if category == "anticoagulant_bleeding":
            return [
                f"Puis-je associer {name_a} et {name_b} sans risque accru de saignement ?",
                "Quelle surveillance ou alternative me conseillez-vous ?",
            ]
        if category == "cns_depression":
            return [
                f"L'association de {name_a} et {name_b} présente-t-elle un risque de somnolence ?",
                "Faut-il adapter la prise ou choisir une autre option ?",
            ]
        return [
            f"Puis-je associer {name_a} et {name_b} dans ma situation ?",
            f"Dois-je espacer les prises entre {name_a} et {name_b} ?",
        ]

    @staticmethod
    def _sentence_mentions_both(
        text: str,
        first_ingredient: str,
        second_ingredient: str,
    ) -> bool:
        """Require both ingredients (or their synonyms/classes) in the same sentence."""
        if not isinstance(text, str) or not text.strip():
            return False
        terms_a = OpenFDAService._expand_ingredient_terms(
            OpenFDAService._validate_ingredient(first_ingredient)
        )
        terms_b = OpenFDAService._expand_ingredient_terms(
            OpenFDAService._validate_ingredient(second_ingredient)
        )
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", text.strip()):
            lowered = sentence.casefold()
            has_a = any(OpenFDAService._contains_term(lowered, t) for t in terms_a)
            has_b = any(OpenFDAService._contains_term(lowered, t) for t in terms_b)
            if has_a and has_b:
                return True
        return False

    @classmethod
    def _fallback_french_explanation(
        cls,
        name_a: str,
        name_b: str,
        category: str,
        evidence: list[dict[str, Any]],
    ) -> str:
        """Provide a plain-language French 2-sentence fallback grounded in the excerpt."""
        combined_text = " ".join(
            item.get("text", "").casefold()
            for item in evidence
            if isinstance(item, dict) and isinstance(item.get("text"), str)
        )
        if category == "nsaid_aspirin_bleeding":
            if "heart attack" in combined_text or "stroke" in combined_text or "benefit" in combined_text:
                return (
                    f"L'association de {name_a} et {name_b} peut diminuer l'effet protecteur "
                    "de l'aspirine pour le cœur et augmenter le risque de saignement de l'estomac. "
                    "Demandez conseil avant de les prendre ensemble."
                )
            return (
                f"Ces deux médicaments ({name_a} et {name_b}) peuvent augmenter le risque de saignement de l'estomac. "
                "Demandez conseil avant de les prendre ensemble."
            )
        if category == "anticoagulant_bleeding":
            return (
                f"L'association de {name_a} et {name_b} peut augmenter le risque de saignement. "
                "Demandez l'avis de votre médecin ou pharmacien avant de les prendre ensemble."
            )
        if category == "cns_depression":
            return (
                f"Prendre {name_a} et {name_b} ensemble peut provoquer une somnolence importante ou gêner la respiration. "
                "Demandez conseil à un professionnel de santé avant de les associer."
            )
        if "monitor" in combined_text or "concentration" in combined_text or "plasma" in combined_text:
            return (
                f"La notice officielle mentionne que l'association de {name_a} et {name_b} "
                "peut modifier l'effet ou la concentration d'un des médicaments. "
                "Consultez l'extrait de la notice ci-dessous pour vérifier le contexte."
            )
        if "bleeding" in combined_text or "gastrointestinal" in combined_text or "ulcer" in combined_text:
            return (
                f"La notice officielle évoque un risque digestif ou de saignement lors de l'association de {name_a} et {name_b}. "
                "Consultez l'extrait officiel ci-dessous avant d'associer ces traitements."
            )
        if "decrease" in combined_text or "reduce" in combined_text or "increase" in combined_text:
            return (
                f"La notice officielle signale une modification possible de l'effet entre {name_a} et {name_b}. "
                "Vérifiez l'extrait officiel ci-dessous avec votre pharmacien ou médecin."
            )
        return (
            f"La notice officielle mentionne {name_a} et {name_b} ensemble dans la rubrique des interactions. "
            "Consultez l'extrait officiel ci-dessous pour en vérifier la portée."
        )

    @staticmethod
    def _cap_two_sentences(text: str) -> str:
        """Keep at most 2 concise sentences."""
        cleaned = " ".join(text.strip().split())
        if not cleaned:
            return ""
        sentences = re.split(r"(?<=[.!?])\s+", cleaned)
        return " ".join(sentences[:2]).strip()

    @classmethod
    def _apply_french_explanation_and_questions(
        cls,
        pair: dict[str, Any],
        gemini_finding: dict[str, Any] | None,
    ) -> None:
        """Populate French 2-sentence explanation and 2 specific questions on the pair."""
        readable_a = cls._readable_ingredient(pair.get("first_active_ingredient", "")) or pair.get("drug_a", "")
        readable_b = cls._readable_ingredient(pair.get("second_active_ingredient", "")) or pair.get("drug_b", "")
        category = pair.get("category", "generic_label_mention")
        existing_desc = pair.get("description", "")
        fallback_text = (
            existing_desc
            if pair.get("rule_id") and isinstance(existing_desc, str) and existing_desc.strip()
            else cls._fallback_french_explanation(
                readable_a, readable_b, category, pair.get("evidence", [])
            )
        )
        existing_qs = pair.get("pharmacist_questions")
        fallback_questions = (
            existing_qs
            if isinstance(existing_qs, list) and len(existing_qs) >= 2
            else cls._default_pair_questions(readable_a, readable_b, category)
        )

        explanation_text = ""
        questions: list[str] = []
        if isinstance(gemini_finding, dict) and gemini_finding.get("status") in ("success", "partial"):
            data = gemini_finding.get("explanation")
            if isinstance(data, dict):
                raw_expl = data.get("explanation")
                if isinstance(raw_expl, str) and raw_expl.strip():
                    explanation_text = cls._cap_two_sentences(raw_expl)
                raw_qs = data.get("pharmacist_questions")
                if isinstance(raw_qs, list):
                    questions = [
                        q.strip()
                        for q in raw_qs
                        if isinstance(q, str) and q.strip()
                    ][:2]

        pair["description"] = explanation_text or fallback_text
        pair["pharmacist_questions"] = questions if len(questions) >= 1 else fallback_questions

    @classmethod
    def _source_severity(cls, evidence: list[dict[str, Any]]) -> str | None:
        """Return a severity only when every source-defined value agrees."""
        values = {
            item["severity"].strip()
            for item in evidence
            if isinstance(item, dict)
            and isinstance(item.get("severity"), str)
            and item["severity"].strip()
        }
        return next(iter(values)) if len(values) == 1 else None

    @staticmethod
    def _source_mechanism(evidence: list[dict[str, Any]]) -> str | None:
        """Return one source-defined mechanism without merging interpretations."""
        mechanisms = {
            item["mechanism"].strip()
            for item in evidence
            if isinstance(item, dict)
            and isinstance(item.get("mechanism"), str)
            and item["mechanism"].strip()
        }
        return next(iter(mechanisms)) if len(mechanisms) == 1 else None

    @staticmethod
    def _source_recommendations(evidence: list[dict[str, Any]]) -> list[str]:
        """Deduplicate only recommendations explicitly supplied by sources."""
        recommendations: list[str] = []
        for item in evidence:
            values = item.get("recommendations") if isinstance(item, dict) else None
            if not isinstance(values, list):
                continue
            for value in values:
                if (
                    isinstance(value, str)
                    and value.strip()
                    and value.strip() not in recommendations
                ):
                    recommendations.append(value.strip())
        return recommendations

    @staticmethod
    def _valid_reference(reference: Any) -> bool:
        """Require an identifiable reference, never a source name alone."""
        if isinstance(reference, str):
            return bool(reference.strip())
        if isinstance(reference, dict):
            return any(
                isinstance(reference.get(key), str)
                and bool(reference[key].strip())
                for key in ("url", "id", "set_id", "version", "reference")
            )
        return False

    @classmethod
    def _validate_evidence(
        cls,
        supplied: list[dict[str, Any]] | None,
        requested_participants: list[str],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Accept evidence only with text, a source, and requested participants."""
        if supplied is None:
            return [], []
        if not isinstance(supplied, list):
            return [], [
                cls._error(
                    "input",
                    "invalid_evidence",
                    "Verified interaction evidence must be a list.",
                )
            ]
        requested = {cls._normalize_name(name) for name in requested_participants}
        valid: list[dict[str, Any]] = []
        errors: list[dict[str, Any]] = []
        for item in supplied:
            participants = item.get("participants") if isinstance(item, dict) else None
            text = item.get("text") if isinstance(item, dict) else None
            source = item.get("source") if isinstance(item, dict) else None
            reference = item.get("reference") if isinstance(item, dict) else None
            severity = item.get("severity") if isinstance(item, dict) else None
            mechanism = item.get("mechanism") if isinstance(item, dict) else None
            recommendations = (
                item.get("recommendations") if isinstance(item, dict) else None
            )
            if (
                not isinstance(participants, list)
                or len(participants) != 2
                or not all(isinstance(participant, str) for participant in participants)
                or not isinstance(text, str)
                or not text.strip()
                or not isinstance(source, dict)
                or not isinstance(source.get("name"), str)
                or not source["name"].strip()
                or not all(isinstance(key, str) for key in source)
                or not cls._valid_reference(reference)
                or (
                    severity is not None
                    and (not isinstance(severity, str) or not severity.strip())
                )
                or (
                    mechanism is not None
                    and (not isinstance(mechanism, str) or not mechanism.strip())
                )
                or (
                    recommendations is not None
                    and (
                        not isinstance(recommendations, list)
                        or any(
                            not isinstance(recommendation, str)
                            or not recommendation.strip()
                            for recommendation in recommendations
                        )
                    )
                )
            ):
                errors.append(
                    cls._error(
                        "input",
                        "invalid_evidence",
                        "Interaction evidence must include two participants, text, "
                        "an identifiable source, and a verifiable reference.",
                    )
                )
                continue
            normalized = {cls._normalize_name(participant) for participant in participants}
            if not normalized.issubset(requested) or len(normalized) != 2:
                errors.append(
                    cls._error(
                        "input",
                        "unmatched_evidence",
                        "Interaction evidence participants do not match the request.",
                    )
                )
                continue
            valid.append(
                {
                    "participants": [participant.strip() for participant in participants],
                    "text": text,
                    "source": source.copy(),
                    "reference": (
                        reference.copy()
                        if isinstance(reference, dict)
                        else reference.strip()
                    ),
                    **(
                        {"severity": severity.strip()}
                        if isinstance(severity, str) and severity.strip()
                        else {}
                    ),
                    **(
                        {"mechanism": mechanism.strip()}
                        if isinstance(mechanism, str) and mechanism.strip()
                        else {}
                    ),
                    **(
                        {
                            "recommendations": [
                                recommendation.strip()
                                for recommendation in recommendations
                            ]
                        }
                        if isinstance(recommendations, list)
                        else {}
                    ),
                }
            )
        return valid, errors

    @classmethod
    def _evidence_for_pair(
        cls,
        evidence: list[dict[str, Any]],
        first_aliases: list[str],
        second_aliases: list[str],
    ) -> list[dict[str, Any]]:
        """Select evidence whose two participants match this requested pair."""
        first_names = {cls._normalize_name(name) for name in first_aliases}
        second_names = {cls._normalize_name(name) for name in second_aliases}
        return [
            item
            for item in evidence
            if (
                (
                    cls._normalize_name(item["participants"][0]) in first_names
                    and cls._normalize_name(item["participants"][1]) in second_names
                )
                or (
                    cls._normalize_name(item["participants"][1]) in first_names
                    and cls._normalize_name(item["participants"][0]) in second_names
                )
            )
        ]

    @staticmethod
    def _validate_names(
        medications: Any, foods: Any
    ) -> dict[str, Any] | None:
        """Validate medication and optional food input lists."""
        if not isinstance(medications, list) or not medications:
            return CloudEngine._error(
                "input",
                "invalid_medications",
                "Provide at least one medication.",
            )
        if any(not isinstance(name, str) or not name.strip() for name in medications):
            return CloudEngine._error(
                "input",
                "invalid_medication_name",
                "Medication names must be non-empty strings.",
            )
        if foods is not None and (
            not isinstance(foods, list)
            or any(not isinstance(food, str) or not food.strip() for food in foods)
        ):
            return CloudEngine._error(
                "input",
                "invalid_food_name",
                "Food names must be non-empty strings.",
            )
        return None

    @classmethod
    def _validate_confirmed_identities(
        cls,
        medications: list[str],
        confirmed_identities: Any,
    ) -> dict[str, Any] | None:
        """Require one valid, exact RxNorm selection for every medication."""
        if not isinstance(confirmed_identities, list):
            return cls._error(
                "user_confirmation",
                "incomplete_identity_confirmation",
                "A RxNorm selection is required for every medication.",
            )

        requested = {cls._normalize_name(name) for name in medications}
        selected: set[str] = set()
        for identity in confirmed_identities:
            if not isinstance(identity, dict):
                return cls._error(
                    "user_confirmation",
                    "incomplete_identity_confirmation",
                    "Each RxNorm selection must be a dictionary.",
                )
            original_name = identity.get("original_name")
            name = identity.get("name")
            rxcui = identity.get("rxcui")
            normalized_original = (
                cls._normalize_name(original_name)
                if isinstance(original_name, str)
                else ""
            )
            if (
                not normalized_original
                or normalized_original not in requested
                or normalized_original in selected
                or not isinstance(name, str)
                or not name.strip()
                or not isinstance(rxcui, str)
                or not rxcui.strip().isdigit()
            ):
                return cls._error(
                    "user_confirmation",
                    "incomplete_identity_confirmation",
                    "A valid RxNorm selection is required for every medication.",
                )
            selected.add(normalized_original)

        if selected != requested:
            return cls._error(
                "user_confirmation",
                "incomplete_identity_confirmation",
                "A RxNorm selection is required for every medication.",
            )
        return None

    @staticmethod
    def _normalize_name(name: str) -> str:
        """Normalize whitespace and case for participant matching only."""
        return " ".join(name.casefold().split())

    @staticmethod
    def _service_exception_code(exc: Exception) -> str:
        """Classify known service exceptions without exposing exception content."""
        name = type(exc).__name__.casefold()
        if "timeout" in name:
            return "timeout"
        if "network" in name or "connection" in name or "requestexception" in name:
            return "network_error"
        if "api" in name or "http" in name:
            return "api_error"
        return "unexpected_error"

    @staticmethod
    def _service_exception_message(exc: Exception) -> str:
        """Return a generic, non-sensitive message for a service exception."""
        name = type(exc).__name__.casefold()
        if "timeout" in name:
            return "The service request timed out."
        if "network" in name or "connection" in name or "requestexception" in name:
            return "The service could not be reached."
        if "api" in name or "http" in name:
            return "The service returned an API error."
        return "An unexpected service error occurred."

    @staticmethod
    def _error(
        stage: str,
        code: str,
        message: str,
        *,
        medication: str | None = None,
        error_type: str | None = None,
    ) -> dict[str, Any]:
        """Build a classified error item without retaining sensitive details."""
        error: dict[str, Any] = {
            "stage": stage,
            "code": code,
            "message": message,
        }
        if medication is not None:
            error["medication"] = medication
        if error_type is not None:
            error["error_type"] = error_type
        return error

    def _input_error(self, message: str) -> dict[str, Any]:
        """Return an error envelope for invalid orchestration input."""
        return self._result(
            "error",
            medications=[],
            warnings=[],
            interaction_analysis=self._no_evidence_analysis([]),
            errors=[self._error("input", "invalid_input", message)],
            requires_user_confirmation=True,
        )

    @staticmethod
    def _no_evidence_analysis(participants: list[Any]) -> dict[str, Any]:
        """State explicitly that no pair-specific conclusion can be drawn."""
        valid_participants = [
            participant for participant in participants if isinstance(participant, str)
        ]
        return {
            "status": "partial",
            "findings": [],
            "unsupported_pairs": [],
            "participants": valid_participants,
            "message": (
                "Aucune preuve d'interaction spécifique à une paire n'est "
                "disponible. L'absence de données ne prouve pas l'absence "
                "d'interaction ou de risque."
            ),
            "is_exhaustive": False,
        }

    @staticmethod
    def _result(
        status: str,
        *,
        medications: list[dict[str, Any]],
        warnings: list[Any],
        interaction_analysis: dict[str, Any],
        errors: list[dict[str, Any]],
        requires_user_confirmation: bool,
        source: list[str] | None = None,
    ) -> dict[str, Any]:
        """Build the consistent public Cloud Engine result."""
        return {
            "status": status,
            "source": source or [],
            "medications": medications,
            "warnings": warnings,
            "interaction_analysis": interaction_analysis,
            "errors": errors,
            "requires_user_confirmation": requires_user_confirmation,
            "is_exhaustive": False,
        }

    @staticmethod
    def _sources_used(
        medications: list[dict[str, Any]],
        interaction_analysis: dict[str, Any],
    ) -> list[str]:
        """List only services that contributed to this result."""
        sources: list[str] = []
        if any(
            medication["identity_status"] != "awaiting_user_confirmation"
            for medication in medications
        ):
            sources.append("RxNorm")
        if any(
            medication.get("safety_information") is not None
            for medication in medications
        ):
            sources.append("OpenFDA")
        if any(
            finding.get("source") is not None
            for finding in interaction_analysis["findings"]
        ):
            sources.append("Gemini")
        for pair in interaction_analysis.get("pairs", []):
            if not isinstance(pair, dict):
                continue
            for source in pair.get("sources_used", []):
                if (
                    isinstance(source, str)
                    and source not in sources
                ):
                    sources.append(source)
        return sources
