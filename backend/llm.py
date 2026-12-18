"""
LLM grounding module for Sugarcane Leaf AI.

Combines the vision prediction, Grad-CAM explanation, and retrieved
agricultural documents into a report. Supports OpenAI, Ollama, and a
deterministic offline fallback.

Important: generated guidance is informational. Verify agricultural
treatments against current official recommendations before use.
"""

import os
from typing import Any, Dict, List, Optional


class SugarcaneLLMAdvisor:
    def __init__(self):
        self.provider = os.getenv("LLM_PROVIDER", "expert_offline").lower()
        self.openai_key = os.getenv("OPENAI_API_KEY", "")
        self.openai_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.ollama_host = os.getenv(
            "OLLAMA_HOST", "http://localhost:11434"
        ).rstrip("/")
        self.ollama_model = os.getenv("OLLAMA_MODEL", "llama3")

    def generate_grounded_diagnosis(
        self,
        prediction: Dict[str, Any],
        xai_explanation: Dict[str, Any],
        retrieved_contexts: List[Dict[str, Any]],
        farmer_notes: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Generate a diagnosis report grounded in retrieved documents."""
        disease = prediction.get("primary_prediction", "Unknown")
        conf_pct = float(prediction.get("confidence_percent", 0.0) or 0.0)
        uncertainty = float(prediction.get("uncertainty", 0.0) or 0.0)

        prompt = self._build_prompt(
            disease,
            conf_pct,
            uncertainty,
            xai_explanation or {},
            retrieved_contexts or [],
            farmer_notes,
        )

        if (
            self.provider == "openai"
            and self.openai_key
            and not self.openai_key.startswith("your_")
        ):
            try:
                import openai

                client = openai.OpenAI(api_key=self.openai_key)
                response = client.chat.completions.create(
                    model=self.openai_model,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You provide cautious sugarcane disease guidance. "
                                "Use retrieved evidence only, distinguish predictions "
                                "from confirmed diagnoses, and never invent citations "
                                "or pesticide instructions."
                            ),
                        },
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.2,
                )
                raw_text = response.choices[0].message.content or ""
                return self._parse_llm_response(
                    raw_text, retrieved_contexts or [], "openai"
                )
            except Exception as error:
                print(f"OpenAI call failed; using fallback: {error}")

        if self.provider == "ollama":
            try:
                import requests

                payload = {
                    "model": self.ollama_model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": 0.2},
                }
                response = requests.post(
                    f"{self.ollama_host}/api/generate",
                    json=payload,
                    timeout=180,
                )
                response.raise_for_status()
                raw_text = response.json().get("response", "")
                if raw_text.strip():
                    return self._parse_llm_response(
                        raw_text, retrieved_contexts or [], "ollama"
                    )
                print("Ollama returned an empty response; using fallback.")
            except Exception as error:
                print(f"Ollama call failed; using fallback: {error}")

        return self._generate_offline_grounded_response(
            disease,
            conf_pct,
            uncertainty,
            xai_explanation or {},
            retrieved_contexts or [],
        )

    def _build_prompt(
        self,
        disease,
        conf_pct,
        uncertainty,
        xai_explanation,
        contexts,
        farmer_notes,
    ):
        """Build the prompt. Keep all prompt text inside this string."""
        context_parts = []
        for index, chunk in enumerate(contexts, start=1):
            source = chunk.get("source", "Unknown")
            url = chunk.get("source_url", "")
            text = chunk.get("text", "")
            context_parts.append(
                f"[Document {index}]\n"
                f"Source: {source}\n"
                f"URL: {url}\n"
                f"Disease: {chunk.get('disease', 'Unknown')}\n"
                f"Text: {text}"
            )

        context_str = "\n\n".join(context_parts) or (
            "No relevant agricultural documents were retrieved."
        )

        prompt = f"""
Sugarcane Diagnostic Case:
- Model classification: {disease}
- Model confidence: {conf_pct:.2f}%
- Uncertainty score: {uncertainty}
- Grad-CAM summary: {xai_explanation.get('summary', 'N/A')}
- Focus region: {xai_explanation.get('focus_region', 'N/A')}
- Farmer notes: {farmer_notes or 'None provided'}

Retrieved agricultural evidence:
{context_str}

Instructions:
1. Explain symptoms the farmer should inspect and compare them with the
   retrieved evidence. An image prediction alone does not confirm disease.
2. If confidence is below 60%, clearly state that the prediction is uncertain
   and recommend field inspection by a qualified agricultural expert.
   Even at 60% or above, explain that confidence is not proof of correctness.
3. Do not invent symptoms, treatments, pesticide dosages, resistant varieties,
   sett-treatment procedures, or citations.
4. Mention a chemical treatment or dosage only when a relevant retrieved source
   explicitly supports it. Preserve the source's conditions and dosage exactly.
   If evidence is insufficient or conflicting, do not recommend spraying; ask
   the farmer to consult current official agricultural guidance.
5. Give cultural-management advice only when supported by relevant retrieved
   evidence. Do not treat a Kaggle question-and-answer as official guidance.
6. Cite only source names and URLs present in the retrieved evidence.
7. Separate the model's prediction from facts supported by the sources.

Write a clear report with headings. If the evidence is insufficient, say so.
"""
        return prompt

    def _parse_llm_response(
        self,
        text: str,
        contexts: List[Dict[str, Any]],
        provider: str,
    ) -> Dict[str, Any]:
        """Normalize provider output to the structure used by the app."""
        sources = []
        for chunk in contexts:
            sources.append(
                {
                    "title": chunk.get("title"),
                    "source": chunk.get("source"),
                    "url": chunk.get("source_url"),
                }
            )

        return {
            "engine": provider,
            "raw_report": text,
            "sources": sources,
        }

    def _generate_offline_grounded_response(
        self,
        disease: str,
        conf_pct: float,
        uncertainty: float,
        xai_explanation: Dict[str, Any],
        retrieved_contexts: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Produce a conservative offline report from retrieved evidence."""
        focus_region = xai_explanation.get("focus_region", "leaf area")
        summary = xai_explanation.get("summary", "No explanation available.")

        matching = [
            chunk
            for chunk in retrieved_contexts
            if str(chunk.get("disease", "")).strip().lower()
            in disease.strip().lower()
            or disease.strip().lower()
            in str(chunk.get("disease", "")).strip().lower()
        ]

        evidence_chunks = matching or retrieved_contexts
        symptom_checks = []
        chemical_recs = []
        cultural_recs = []
        sources = []

        for chunk in evidence_chunks:
            text = str(chunk.get("text", ""))
            for line in text.splitlines():
                stripped = line.strip()
                lower = stripped.lower()
                if lower.startswith("diagnostic symptoms:"):
                    symptom_checks.append(
                        stripped.split(":", 1)[1].strip()
                    )
                if (
                    lower.startswith("chemical spray")
                    or lower.startswith("chemical treatment")
                    or lower.startswith("chemical control")
                ):
                    chemical_recs.append(stripped)
                if (
                    lower.startswith("cultural control:")
                    or lower.startswith("cultural management:")
                ):
                    cultural_recs.append(stripped.split(":", 1)[1].strip())

            sources.append(
                {
                    "title": chunk.get("title", ""),
                    "disease": chunk.get("disease", disease),
                    "source": chunk.get("source", "Unknown"),
                    "url": chunk.get("source_url", ""),
                }
            )

        low_confidence = conf_pct < 60.0
        if low_confidence:
            confidence_message = (
                f"WARNING: The model confidence is {conf_pct:.2f}%, below 60%. "
                "This is an uncertain prediction, not a confirmed diagnosis. "
                "Inspect the crop and consult a qualified agricultural expert."
            )
        else:
            confidence_message = (
                f"The model confidence is {conf_pct:.2f}%. This is a model score, "
                "not proof of a confirmed diagnosis. Verify symptoms in the field."
            )

        symptoms_text = (
            "\n".join(f"- {item}" for item in dict.fromkeys(symptom_checks))
            if symptom_checks
            else (
                "No specific diagnostic symptom line was found in the retrieved "
                "documents. Compare the actual leaf symptoms with current official "
                "agricultural guidance."
            )
        )

        # Do not present unverified or loosely matched chemical advice as a
        # recommendation in the deterministic fallback.
        chemical_text = (
            "The retrieved material contains chemical-related text, but this "
            "offline fallback cannot verify whether its treatment and dosage are "
            "appropriate for this field. Check current official TNAU guidance or "
            "consult an agricultural officer before applying any pesticide."
            if chemical_recs
            else (
                "No sufficiently explicit chemical-treatment recommendation was "
                "identified. Do not infer a spray or dosage; consult current "
                "official agricultural guidance."
            )
        )

        cultural_text = (
            "\n".join(f"- {item}" for item in dict.fromkeys(cultural_recs))
            if cultural_recs
            else (
                "No specific cultural-management recommendation was identified "
                "in the retrieved evidence."
            )
        )

        source_text = (
            "\n".join(
                f"- {item.get('source') or 'Unknown'}: "
                f"{item.get('url') or 'URL not provided'}"
                for item in sources
            )
            if sources
            else "No source documents were retrieved."
        )

        report = f"""
### Sugarcane Leaf Diagnostic Summary

{confidence_message}

**Model prediction:** {disease}

**Explainable AI summary:** {summary}
**Highlighted region:** {focus_region}

### Symptoms to verify
{symptoms_text}

### Chemical treatment
{chemical_text}

### Cultural management
{cultural_text}

### Retrieved sources
{source_text}

**Note:** This is decision support, not a definitive plant diagnosis. Verify the
crop symptoms and treatment choices with current official agricultural guidance.
""".strip()

        return {
            "engine": "expert_grounded_offline",
            "disease": disease,
            "confidence_percent": conf_pct,
            "uncertainty": uncertainty,
            "report_markdown": report,
            "raw_report": report,
            "chemical_recommendations": chemical_recs,
            "cultural_recommendations": cultural_recs,
            "verification_symptoms": symptom_checks,
            "recommended_varieties": [],
            "sources": sources,
        }


_llm_advisor = None


def get_llm_advisor():
    global _llm_advisor
    if _llm_advisor is None:
        _llm_advisor = SugarcaneLLMAdvisor()
    return _llm_advisor
