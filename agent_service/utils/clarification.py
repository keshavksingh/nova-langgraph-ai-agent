"""Clarification option builder for ambiguous user queries."""

import re


def build_clarification_options(intent_result):
    """Build dynamic clarification options based on query context."""
    entities = intent_result.get("entities", [])

    # Category-specific options when entities hint at a product domain
    category_options = {
        "cleaning": [
            {"label": "Robot vacuum (RoboCleaner)", "value": "product_inquiry:RoboCleaner"},
            {"label": "Vacuum cleaner (SuperVac)", "value": "product_inquiry:SuperVac"},
            {"label": "Washing machine (UltraWasher)", "value": "product_inquiry:UltraWasher"},
        ],
        "kitchen": [
            {"label": "Blender (MegaBlender)", "value": "product_inquiry:MegaBlender"},
            {"label": "Electric kettle (EcoKettle)", "value": "product_inquiry:EcoKettle"},
        ],
        "smart_home": [
            {"label": "Smart lighting (SmartLamp)", "value": "product_inquiry:SmartLamp"},
            {"label": "Air purifier (AirPurifier)", "value": "product_inquiry:AirPurifier"},
            {"label": "Noise canceller (NoiseCanceller)", "value": "product_inquiry:NoiseCanceller"},
        ],
    }

    # Check if entities match any category keywords (word-boundary matching)
    entity_text = " ".join(entities).lower()
    cleaning_keywords = {"clean", "vacuum", "wash", "mop", "floor", "dust"}
    kitchen_keywords = {"blend", "cook", "kitchen", "kettle", "boil", "smoothie", "mix"}
    smart_keywords = {"smart", "lamp", "light", "air", "noise", "purif"}

    def _has_keyword(text, keywords):
        return any(re.search(r'\b' + kw, text) for kw in keywords)

    if _has_keyword(entity_text, cleaning_keywords):
        return category_options["cleaning"]
    elif _has_keyword(entity_text, kitchen_keywords):
        return category_options["kitchen"]
    elif _has_keyword(entity_text, smart_keywords):
        return category_options["smart_home"]

    # Default: broad intent-based options
    options = [
        {"label": "Find a product by category", "value": "product_inquiry"},
        {"label": "Compare prices", "value": "price_check"},
        {"label": "Check warranty coverage", "value": "warranty_question"},
        {"label": "Compare two or more products", "value": "comparison"},
    ]
    return options
