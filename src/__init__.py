"""Resume–JD compatibility research package.

Pipeline order (see README): parser -> preprocessing -> profiles / jd_parser ->
skill_extraction + skill_normalization -> info_extraction -> tfidf_matcher +
semantic_matcher -> feature_engineering -> models -> explainability ->
recommendations, orchestrated by pipeline.
"""
__version__ = "0.1.0"
