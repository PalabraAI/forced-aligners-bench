import os
import re
import json
import shutil
import tarfile
import requests
import numpy as np
import pandas as pd
from tqdm import tqdm
import soundfile as sf
from typing import List
from pathlib import Path
from urllib.parse import urlparse, unquote
from huggingface_hub import list_repo_files

def make_url(dataset_id, fp):
    return f'https://huggingface.co/datasets/{dataset_id}/resolve/main/{fp}'

def get_files_hf_dataset(repo_id,hf_token):
    files = list_repo_files(repo_id=repo_id, repo_type="dataset")
    return files

def _get_filename_from_url(url: str) -> str:
    parsed_url = urlparse(url)
    filename = os.path.basename(unquote(parsed_url.path))
    if not filename:
        # Fallback filename if URL doesn’t end with something
        filename = "downloaded.tar"
    return filename

def download_and_extract_if_needed(hf_url: str, hf_token: str = None, target_dir: str = ".", pbar_postfix: str = "") -> None:
    """
    Download a .tar file from Hugging Face Hub (using an optional token),
    show progress bars for both download and extraction, then extract 
    contents into `target_dir` and remove the .tar.

    :param hf_url: Direct link to the .tar file on HF Hub 
                   (e.g. "https://huggingface.co/...")
    :param hf_token: Optional Hugging Face token (Bearer token) 
                     if the file is private
    :param target_dir: Directory to save and extract .tar contents
    """
    os.makedirs(target_dir, exist_ok=True)

    # Derive filename from the URL
    filename = _get_filename_from_url(hf_url)
    dl_path = os.path.join(target_dir, filename)

    # Prepare headers (token if provided)
    headers = {}
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"

    # Download with progress bar
    with requests.get(hf_url, headers=headers, stream=True) as r:
        r.raise_for_status()
        total_size = int(r.headers.get("Content-Length", 0))
        block_size = 1024  # 1 KiB
        with open(dl_path, "wb") as f, tqdm(
            total=total_size, unit="B", unit_scale=True, desc=f"Downloading {filename}{pbar_postfix}"
        ) as pbar:
            for chunk in r.iter_content(chunk_size=block_size):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))

    if dl_path.endswith((".tar", ".tar.gz", ".tgz")):
        # Determine the mode for tarfile.open based on the file extension
        if dl_path.endswith((".tar.gz", ".tgz")):
            mode = "r:gz"
        else:
            mode = "r"
        
        # Extract with progress bar (per file)
        with tarfile.open(dl_path, mode) as tar_ref:
            members = tar_ref.getmembers()
    
            # Determine the common prefix (top-level folder) if it exists.
            top_level = os.path.commonprefix([member.name.split(os.path.sep)[0] for member in members])
            if top_level:
                # Verify that indeed all files are under the same top directory.
                if all(member.name.startswith(top_level + os.path.sep) for member in members if member.name):
                    top_level_folder = top_level + os.path.sep
                else:
                    top_level_folder = ""
            else:
                top_level_folder = ""
    
            with tqdm(total=len(members), desc=f"Extracting {filename}{pbar_postfix}") as pbar:
                for member in members:
                    # Modify the member name to remove the top-level directory if present
                    if top_level_folder and member.name.startswith(top_level_folder):
                        member.name = member.name[len(top_level_folder):]
                    tar_ref.extract(member, path=target_dir)
                    pbar.update(1)
    
        # Remove the tar file after extraction
        os.remove(dl_path)
    else:
        target_dir = Path(target_dir)
        shutil.move(dl_path,target_dir/filename)