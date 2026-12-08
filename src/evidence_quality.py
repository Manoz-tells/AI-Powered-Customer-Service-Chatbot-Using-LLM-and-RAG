from pathlib import Path


class EvidenceQualityChecker:
    """
    Checks whether extracted evidence is usable and whether
    the image/text quality meets verification thresholds.
    """

    MIN_TEXT_LENGTH = 10
    MIN_IMAGE_EDGE_STDDEV = 8.0
    MIN_IMAGE_WIDTH = 100
    MIN_IMAGE_HEIGHT = 100
    MIN_OCR_CONFIDENCE = 50.0

    def check_image_quality(self, file_path):
        """Inspect image resolution and edge sharpness to catch blurred or blank images."""
        if not file_path:
            return {"quality": "GOOD", "usable": True, "reason": "NO_IMAGE_PATH"}

        path = Path(file_path)
        if not path.exists() or path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
            return {"quality": "GOOD", "usable": True, "reason": "NON_IMAGE_FILE"}

        try:
            from PIL import Image, ImageFilter, ImageStat

            with Image.open(path) as img:
                width, height = img.size
                if width < self.MIN_IMAGE_WIDTH or height < self.MIN_IMAGE_HEIGHT:
                    return {
                        "quality": "LOW",
                        "usable": False,
                        "reason": "IMAGE_RESOLUTION_TOO_LOW",
                        "dimensions": (width, height),
                    }

                gray = img.convert("L")
                edges = gray.filter(ImageFilter.FIND_EDGES)
                edge_stddev = ImageStat.Stat(edges).stddev[0]

                if edge_stddev < self.MIN_IMAGE_EDGE_STDDEV:
                    return {
                        "quality": "LOW",
                        "usable": False,
                        "reason": "IMAGE_TOO_BLURRY",
                        "edge_sharpness": round(edge_stddev, 2),
                    }

                return {
                    "quality": "GOOD",
                    "usable": True,
                    "reason": "IMAGE_QUALITY_OK",
                    "edge_sharpness": round(edge_stddev, 2),
                }
        except ImportError:
            return {"quality": "GOOD", "usable": True, "reason": "PILLOW_UNAVAILABLE"}
        except Exception:
            return {"quality": "LOW", "usable": False, "reason": "IMAGE_UNREADABLE"}

    def check_text_quality(self, text):
        if not text or not text.strip():
            return {
                "quality": "LOW",
                "usable": False,
                "reason": "NO_TEXT_EXTRACTED"
            }

        cleaned_text = text.strip()

        if len(cleaned_text) < self.MIN_TEXT_LENGTH:
            return {
                "quality": "LOW",
                "usable": False,
                "reason": "TEXT_TOO_SHORT"
            }

        alphanumeric_count = sum(
            character.isalnum()
            for character in cleaned_text
        )

        if alphanumeric_count < 10:
            return {
                "quality": "LOW",
                "usable": False,
                "reason": "INSUFFICIENT_READABLE_CONTENT"
            }

        return {
            "quality": "GOOD",
            "usable": True,
            "reason": "TEXT_READABLE"
        }

    def check_evidence(self, evidence):
        if not evidence:
            return {
                "quality": "LOW",
                "usable": False,
                "reason": "NO_EVIDENCE"
            }

        evidence_count = sum(
            len(values)
            for values in evidence.values()
            if isinstance(values, list)
        )

        if evidence_count == 0:
            return {
                "quality": "LOW",
                "usable": False,
                "reason": "NO_STRUCTURED_EVIDENCE"
            }

        return {
            "quality": "GOOD",
            "usable": True,
            "reason": "STRUCTURED_EVIDENCE_FOUND",
            "evidence_count": evidence_count
        }

    def check(self, text, evidence, file_path=None, ocr_confidence=None):
        if file_path is not None:
            image_result = self.check_image_quality(file_path)
            if not image_result["usable"]:
                return {
                    "quality": "LOW",
                    "usable": False,
                    "reason": image_result["reason"],
                    "image_check": image_result,
                }

        if ocr_confidence is not None and float(ocr_confidence) < self.MIN_OCR_CONFIDENCE:
            return {
                "quality": "LOW",
                "usable": False,
                "reason": "LOW_OCR_CONFIDENCE",
                "ocr_confidence": float(ocr_confidence),
            }

        text_result = self.check_text_quality(text)
        evidence_result = self.check_evidence(evidence)

        if not text_result["usable"]:
            return {
                "quality": "LOW",
                "usable": False,
                "reason": text_result["reason"],
                "text_check": text_result,
                "evidence_check": evidence_result
            }

        if not evidence_result["usable"]:
            return {
                "quality": "LOW",
                "usable": False,
                "reason": evidence_result["reason"],
                "text_check": text_result,
                "evidence_check": evidence_result
            }

        return {
            "quality": "GOOD",
            "usable": True,
            "reason": "EVIDENCE_QUALITY_ACCEPTABLE",
            "text_check": text_result,
            "evidence_check": evidence_result
        }
