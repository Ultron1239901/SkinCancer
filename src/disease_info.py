DISEASE_DETAILS = {
	"melanoma": {
		"name": "Melanoma",
		"description": "Potentially serious skin cancer often appearing as asymmetric, irregularly bordered, color‑varied lesions. Can be life-threatening if not caught early.",
		"advice": "Seek urgent professional evaluation. Early detection is critical. Do not rely on this app for diagnosis."
	},
	"basal_cell_carcinoma": {
		"name": "Basal Cell Carcinoma (BCC)",
		"description": "Most common type of skin cancer. Usually appears as pearly, waxy bumps or flat, flesh-colored lesions. Rarely spreads but should be treated.",
		"advice": "Consult a dermatologist for evaluation and treatment. Usually treatable with surgery or other procedures."
	},
	"benign_keratosis": {
		"name": "Benign Keratosis (BKL)",
		"description": "Non-cancerous growths that appear as rough, scaly patches. Common in older adults and usually harmless.",
		"advice": "Monitor for changes. Consult dermatologist if lesions become irritated, change color, or grow rapidly."
	},
	"dermatofibroma": {
		"name": "Dermatofibroma",
		"description": "Benign skin growth that appears as a firm, small bump. Often brownish and may dimple when pinched. Completely harmless.",
		"advice": "No treatment needed unless cosmetically bothersome. Monitor for any changes."
	},
	"melanocytic_nevus": {
		"name": "Melanocytic Nevus (Mole)",
		"description": "Common benign mole. Most people have 10-40 moles. Usually harmless but should be monitored for changes.",
		"advice": "Regular self-exams using ABCDE rule. See dermatologist for any changing, new, or unusual moles."
	},
	"vascular_lesion": {
		"name": "Vascular Lesion",
		"description": "Benign growths of blood vessels, including angiomas, hemangiomas, or other vascular abnormalities. Usually harmless.",
		"advice": "Monitor for changes. Consult dermatologist if lesions bleed, grow rapidly, or cause discomfort."
	},
	"actinic_keratosis": {
		"name": "Actinic Keratosis (AK)",
		"description": "Precancerous scaly patches caused by sun damage. Can develop into squamous cell carcinoma if untreated.",
		"advice": "Consult dermatologist for evaluation and treatment. Regular skin checks important for sun-damaged skin."
	}
}


def get_disease_info(label: str) -> dict:
	"""Return disease info dict for a given class label with defaults if unknown."""
	default = {
		"name": label.capitalize(),
		"description": "No details available for this class.",
		"advice": "Consult a qualified clinician for personalized guidance."
	}
	return DISEASE_DETAILS.get(label, default)
