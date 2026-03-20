"""Medical knowledge base for symptom and disease information."""

import json
from pathlib import Path
from typing import Any


class MedicalKnowledgeBase:
    """In-memory medical knowledge base with inverted indexing."""

    def __init__(self, data_dir: Path | None = None) -> None:
        """
        Initialize the knowledge base.

        Args:
            data_dir: Directory containing knowledge JSON files
        """
        if data_dir is None:
            # Default to src/data relative to this file
            data_dir = Path(__file__).parent.parent / "data"

        self.data_dir = Path(data_dir)
        self.diseases: dict[str, dict[str, Any]] = {}
        self.symptoms: dict[str, dict[str, Any]] = {}
        self.guidelines: dict[str, dict[str, Any]] = {}

        # Inverted indexes for fast lookup
        self._symptom_to_diseases: dict[str, set[str]] = {}
        self._category_to_diseases: dict[str, set[str]] = {}

        self._load_data()

    def _load_data(self) -> None:
        """Load all knowledge data from JSON files."""
        # Load diseases
        diseases_file = self.data_dir / "diseases.json"
        if diseases_file.exists():
            with open(diseases_file) as f:
                disease_data = json.load(f)
                for disease in disease_data.get("diseases", []):
                    self.diseases[disease["name"]] = disease

        # Load symptoms
        symptoms_file = self.data_dir / "symptoms.json"
        if symptoms_file.exists():
            with open(symptoms_file) as f:
                symptom_data = json.load(f)
                for symptom in symptom_data.get("symptoms", []):
                    self.symptoms[symptom["name"]] = symptom

        # Load guidelines
        guidelines_file = self.data_dir / "guidelines.json"
        if guidelines_file.exists():
            with open(guidelines_file) as f:
                guideline_data = json.load(f)
                for guideline in guideline_data.get("guidelines", []):
                    self.guidelines[guideline["name"]] = guideline

        # Build inverted indexes
        self._build_indexes()

    def _build_indexes(self) -> None:
        """Build inverted indexes for fast lookups."""
        # Symptom to diseases index
        for disease_name, disease in self.diseases.items():
            for symptom in disease.get("symptoms", []):
                symptom_key = symptom.lower()
                if symptom_key not in self._symptom_to_diseases:
                    self._symptom_to_diseases[symptom_key] = set()
                self._symptom_to_diseases[symptom_key].add(disease_name)

            # Category index
            category = disease.get("category", "general")
            if category not in self._category_to_diseases:
                self._category_to_diseases[category] = set()
            self._category_to_diseases[category].add(disease_name)

    def find_diseases_by_symptoms(
        self, symptoms: list[str], threshold: int = 1
    ) -> list[tuple[str, int]]:
        """
        Find diseases that match the given symptoms.

        Args:
            symptoms: List of patient symptoms
            threshold: Minimum number of matching symptoms required

        Returns:
            List of (disease_name, match_count) tuples, sorted by match count
        """
        symptom_matches: dict[str, int] = {}

        for symptom in symptoms:
            symptom_key = symptom.lower()
            # Try exact match first
            matched_diseases = self._symptom_to_diseases.get(symptom_key, set())

            # Try partial match if no exact match
            if not matched_diseases:
                for indexed_symptom, diseases in self._symptom_to_diseases.items():
                    if symptom_key in indexed_symptom or indexed_symptom in symptom_key:
                        matched_diseases.update(diseases)

            for disease in matched_diseases:
                symptom_matches[disease] = symptom_matches.get(disease, 0) + 1

        # Filter by threshold and sort
        results = [
            (disease, count)
            for disease, count in symptom_matches.items()
            if count >= threshold
        ]
        results.sort(key=lambda x: x[1], reverse=True)

        return results

    def get_disease(self, name: str) -> dict[str, Any] | None:
        """Get detailed information about a specific disease."""
        return self.diseases.get(name)

    def get_symptom(self, name: str) -> dict[str, Any] | None:
        """Get detailed information about a specific symptom."""
        return self.symptoms.get(name)

    def get_diseases_by_category(self, category: str) -> list[str]:
        """Get all diseases in a specific category."""
        return list(self._category_to_diseases.get(category.lower(), set()))

    def search_guidelines(self, query: str) -> list[dict[str, Any]]:
        """Search clinical guidelines by keyword."""
        query_lower = query.lower()
        results = []

        for guideline in self.guidelines.values():
            # Search in name, description, and keywords
            if (
                query_lower in guideline.get("name", "").lower()
                or query_lower in guideline.get("description", "").lower()
                or any(
                    query_lower in kw.lower()
                    for kw in guideline.get("keywords", [])
                )
            ):
                results.append(guideline)

        return results

    def get_differential_diagnosis(
        self, primary_disease: str, limit: int = 5
    ) -> list[dict[str, Any]]:
        """
        Get differential diagnoses for a given disease.

        Returns diseases with similar symptom profiles.
        """
        primary = self.get_disease(primary_disease)
        if not primary:
            return []

        primary_symptoms = set(s.lower() for s in primary.get("symptoms", []))

        differentials = []
        for name, disease in self.diseases.items():
            if name == primary_disease:
                continue

            disease_symptoms = set(s.lower() for s in disease.get("symptoms", []))

            # Calculate symptom overlap
            overlap = len(primary_symptoms & disease_symptoms)
            if overlap > 0:
                differentials.append({
                    "name": name,
                    "overlap": overlap,
                    "similarity": overlap / max(len(primary_symptoms), len(disease_symptoms)),
                })

        differentials.sort(key=lambda d: d["similarity"], reverse=True)
        return differentials[:limit]

    def get_symptom_explanations(self, symptoms: list[str]) -> dict[str, str]:
        """Get explanations for given symptoms."""
        explanations = {}
        for symptom in symptoms:
            symptom_info = self.get_symptom(symptom)
            if symptom_info:
                explanations[symptom] = symptom_info.get("description", "")
            else:
                # Try fuzzy match
                for name, info in self.symptoms.items():
                    if symptom.lower() in name.lower() or name.lower() in symptom.lower():
                        explanations[symptom] = info.get("description", "")
                        break
        return explanations

    def get_treatment_guidelines(self, disease: str) -> list[str]:
        """Get treatment guidelines for a disease."""
        disease_info = self.get_disease(disease)
        if disease_info:
            return disease_info.get("treatments", [])
        return []

    def get_all_diseases(self) -> list[str]:
        """Get list of all known diseases."""
        return list(self.diseases.keys())

    def get_all_symptoms(self) -> list[str]:
        """Get list of all known symptoms."""
        return list(self.symptoms.keys())


# Global knowledge base instance
_knowledge_base: MedicalKnowledgeBase | None = None


def get_knowledge_base() -> MedicalKnowledgeBase:
    """Get or create the global knowledge base instance."""
    global _knowledge_base
    if _knowledge_base is None:
        _knowledge_base = MedicalKnowledgeBase()
    return _knowledge_base
