"""
Brain Tumor Ontology Package
----------------------------
RadLex / NCI Thesaurus / SNOMED CT 매핑 + OWL 추론기

사용 예시:
    from ontology import ontology_manager, owl_reasoner

    enriched = ontology_manager.enrich_prediction_result(result)
    reasoning = owl_reasoner.run_differential_diagnosis(result)
"""
from .ontology_manager import OntologyManager
from .owl_reasoner import OWLReasoner
from .radlex_mapper import RADLEX_FEATURES
from .nci_mapper import NCI_TUMOR_CODES
from .snomed_mapper import SNOMED_CLINICAL_TERMS

__all__ = [
    "OntologyManager",
    "OWLReasoner",
    "RADLEX_FEATURES",
    "NCI_TUMOR_CODES",
    "SNOMED_CLINICAL_TERMS",
]
