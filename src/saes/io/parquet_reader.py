"""Parquet data reader implementation for SAES input files."""

import importlib.util
from typing import Any

import pandas as pd

from saes.domain.exceptions import ConfigurationError, InputError
from saes.io.base import DataReader

_PYARROW_INSTALL_HINT = (
    'Reading Parquet files requires the optional "pyarrow" dependency. '
    'Install it with: pip install "saes[parquet]"'
)


class ParquetReader(DataReader):
    """Reads Apache Parquet files compliant with SAES specification."""

    def read(self, source: Any) -> pd.DataFrame:
        """Read Parquet data from a file path or binary buffer.

        Args:
            source: Path string, Path object, or binary file-like buffer.

        Returns:
            pd.DataFrame: Unvalidated raw pandas DataFrame.

        Raises:
            ConfigurationError: If the optional ``pyarrow`` dependency is not installed.
            InputError: If the Parquet file is empty or cannot be parsed/read.
        """
        if importlib.util.find_spec("pyarrow") is None:
            raise ConfigurationError(_PYARROW_INSTALL_HINT)

        try:
            df = pd.read_parquet(source, engine="pyarrow")
            if df.empty:
                raise InputError("Input Parquet file is empty.")
            for col in ("algorithm", "instance", "metric"):
                if col in df.columns:
                    df[col] = df[col].astype(str)
            return df
        except ImportError as e:
            raise ConfigurationError(_PYARROW_INSTALL_HINT) from e
        except (ConfigurationError, InputError):
            raise
        except Exception as e:
            raise InputError(f"Failed to read Parquet input: {e!s}") from e
