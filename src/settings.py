"""Runtime configuration read from Streamlit secrets or the environment.

Keeps the view layer free of secret handling and gives every optional
integration one place to say whether it is configured.
"""
from __future__ import annotations

import os


def secret(name: str, default: str = "") -> str:
    try:
        import streamlit as st
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return os.environ.get(name, default)


def adzuna_credentials() -> tuple[str, str]:
    return secret("ADZUNA_APP_ID"), secret("ADZUNA_APP_KEY")


def adzuna_configured() -> bool:
    return all(adzuna_credentials())
