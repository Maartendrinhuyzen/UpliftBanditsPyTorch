import hashlib
import torch

import pandas as pd
import numpy as np
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List, Tuple
import torch
from huggingface_hub import hf_hub_download

# import logger
import os

# import dataiku


from sentence_transformers import SentenceTransformer


class BaseProcessor(ABC):
    @abstractmethod
    def process_df(self, df: pd.DataFrame) -> torch.Tensor:
        pass


class Preprocessor:
    def __init__(self, embedding_model: str = None):
        if embedding_model:
            self.processor = LanguageModelPreprocessor(embedding_model)
        else:
            self.processor = FeatureHasher()

    def process_df(self, df: pd.DataFrame) -> torch.Tensor:
        return self.processor.process_df(df)

    def process_series(self, series: pd.Series) -> torch.Tensor:
        df = pd.DataFrame([series])  # Treat as single row
        return self.processor.process_df(df)[0]  # Return tensor for that row


class FeatureHasher(BaseProcessor):
    def __init__(self, num_buckets: int = 1000):
        self.num_buckets = num_buckets

    @staticmethod
    def _stable_hash(val: str, buckets: int = 10000) -> int:
        return int(hashlib.md5(str(val).encode()).hexdigest(), 16) % buckets

    def process_df(self, df: pd.DataFrame) -> torch.Tensor:
        hashed_df = df.apply(
            lambda col: col.map(self._stable_hash)
        )  # Future-proof replacement for applymap
        return torch.tensor(hashed_df.values, dtype=torch.float32)


def clone_to_notebook_targetdir(foldername, targetdir, file_prefix=None):
    """
    Clones files from a given Managed Folder
    into a (existing) target directory.

    :param foldername:  name of the Managed Folder
    :param targetdir: the existing local target directory
    :param file_prefix: The prefix of files that needs to be cloned. Optional. Default is None.
                        When None all the files in the folder are copied.
    :return: files in target directory or error (if any)
    """
    import dataiku

    handle = dataiku.Folder(foldername, ignore_flow=True)
    files_in = handle.list_paths_in_partition()

    if file_prefix is not None:
        files_in = [x for x in files_in if x.startswith("/" + file_prefix)]

    for file in files_in:
        try:
            with handle.get_download_stream(file) as f:
                data = f.read()
                file_name = file.split("/")[-1]
                with open(f"{targetdir}/{file_name}", "wb") as w:
                    w.write(data)
        except Exception as e:
            raise
            return f"Exception in reading {file}: {e}"


class LanguageModelPreprocessor(BaseProcessor):
    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "cpu",
        model_dir: str = "temp",
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_dir = os.path.abspath(model_dir)

        # Ensure cache directory exists
        os.makedirs(self.model_dir, exist_ok=True)

        # Force Hugging Face to use this cache directory globally
        os.environ["HF_HOME"] = self.model_dir
        os.environ["TRANSFORMERS_CACHE"] = self.model_dir
        os.environ["HF_DATASETS_CACHE"] = self.model_dir
        os.environ["HF_METRICS_CACHE"] = self.model_dir

        # Load the SentenceTransformer model (will cache entirely within self.model_dir)
        self.encoder = SentenceTransformer(
            model_name,
            device=self.device,
            cache_folder=self.model_dir,
            local_files_only=False,  # Only set True after first download
        )

    def _serialize_row(self, row: pd.Series) -> str:
        """Convert DataFrame row to a string for embedding."""
        return ", ".join(f"{k}={v}" for k, v in row.items())

    def process_df(self, df: pd.DataFrame) -> torch.Tensor:
        """Process entire DataFrame into embeddings."""
        texts = df.apply(self._serialize_row, axis=1)
        embeddings = self.encoder.encode(
            texts.tolist(),
            convert_to_tensor=True,
            device=self.device,
            batch_size=32,
            show_progress_bar=False,
        )
        return embeddings.float()
