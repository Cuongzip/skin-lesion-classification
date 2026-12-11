"""Feature engineering, frozen embedding extraction, metadata, and ROI utilities."""

from src.features.metadata import (
    DEFAULT_PREPROCESSOR_PATH,
    MetadataPreprocessor,
    fit_metadata_preprocessor_from_labels,
    transform_metadata,
)

__all__ = [
    "DEFAULT_PREPROCESSOR_PATH",
    "MetadataPreprocessor",
    "fit_metadata_preprocessor_from_labels",
    "transform_metadata",
]
