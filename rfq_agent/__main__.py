"""Entry point for `python -m rfq_agent`."""

import warnings

# Suppress noisy but harmless warnings on Python 3.9 / macOS.
warnings.filterwarnings("ignore", category=FutureWarning, module="google")
warnings.filterwarnings("ignore", message=".*LangChainPendingDeprecationWarning.*")
warnings.filterwarnings("ignore", message=".*allowed_objects.*")
# urllib3 / LibreSSL — catch both Warning base classes to cover NotOpenSSLWarning
warnings.filterwarnings("ignore", message=".*LibreSSL.*")

from rfq_agent.cli import cli

if __name__ == "__main__":
    cli()
