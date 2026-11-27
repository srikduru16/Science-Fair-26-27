# Ahmed's project handoff

Hi Ahmed! This is the shared science-fair project. Start here to catch up, and ask the assistant to help you through any step.

## What we're studying

We're investigating whether expanding a lung mask around chest X-rays preserves signs of diseases near the lung boundary while reducing a model's sensitivity to background artifacts. The experiment compares seven conditions: 0%, 5%, 10%, 15%, 20%, 25%, and an unmasked baseline. The classifier predicts Pneumonia, Effusion, and Cardiomegaly. See [PROJECT.md](PROJECT.md) for the full research plan and selection rule.

The code trains a separate DenseNet-121 model per condition and selects a margin using validation data. Its shortcut test uses an artificial striped mark. This tests sensitivity to that particular mark, and more work is needed to assess real artifacts. We have not trained or evaluated on real images yet.

## What's in GitHub

- [README.md](README.md) explains the repository, commands, and change history.
- [notebooks/pilot_colab.ipynb](notebooks/pilot_colab.ipynb) is the existing training notebook. It currently expects a repository copy, NIH images, metadata, and matching masks; it does not download the dataset or generate masks.
- [src/masking/](src/masking/) contains data preparation, training, evaluation, and Grad-CAM.
- [SKILLS.md](SKILLS.md) suggests useful skills and learning resources.

The code has passed three small tests and an end-to-end run with synthetic images. Those are pipeline checks, not science results. The intended initial real-data trial is 500 images, before considering a larger 5,000-image pilot. A 500-image sample may have too few positive cases, particularly for Pneumonia, to support a meaningful comparison.

## Current status

The team used [NIH ChestX-ray14 on Box](https://nihcc.app.box.com/v/ChestXray-NIHCC). The first archive, `images_001.tar.gz`, was downloaded through a browser and uploaded to a Google Colab session. That upload was incomplete. Colab reported 1,869,010,379 bytes while the NIH listing reports 2,008,470,987 bytes. Extraction failed with an EOFError. **We have not confirmed a successful re-upload or extraction.**

Colab sessions are separate and temporary. Ahmed's session will not automatically contain the other person's uploaded archive or outputs. The images, metadata, and masks are not in this repository. Large datasets are ignored by Git to avoid filling the repo and personal storage.

## Get to the same stage in Colab

1. Open [Google Colab](https://colab.research.google.com/) and create a notebook. A GPU is useful for later training, though extraction can run on a CPU.
2. Open the NIH link above, select the **images** folder, and download `images_001.tar.gz`. It is about 2 GB. Upload it with Colab's left-hand folder panel to `/content/images_001.tar.gz`. You can remove the computer's download after confirming the upload, if storage is needed.
3. Run the check below. Wait for the upload to finish or retry it if the size is smaller. The expected size is based on the NIH Box listing. The error `Compressed file ended before the end-of-stream marker was reached` commonly indicates an incomplete archive.

```python
from pathlib import Path

archive = Path("/content/images_001.tar.gz")
print(f"Uploaded size: {archive.stat().st_size:,} bytes")
print("Expected size: 2,008,470,987 bytes")
```

4. After the upload finishes, run the following cell to extract a reproducible sample of 500 PNGs into temporary Colab storage and download NIH metadata from the TorchXRayVision repository. This is the cell previously attempted, which failed on the incomplete archive. A complete real-data run of this cell has not yet been verified.

```python
from pathlib import Path
import gzip
import random
import shutil
import tarfile
import urllib.request

archive = Path("/content/images_001.tar.gz")
images = Path("/content/xray_pilot/images")
images.mkdir(parents=True, exist_ok=True)

if not archive.exists():
    raise FileNotFoundError("Upload images_001.tar.gz to /content first.")

with tarfile.open(archive, "r:gz") as tar:
    files = [item for item in tar.getmembers()
             if item.isfile() and item.name.lower().endswith(".png")]
    selected = random.Random(42).sample(files, min(500, len(files)))
    for item in selected:
        with tar.extractfile(item) as source, (images / Path(item.name).name).open("wb") as target:
            shutil.copyfileobj(source, target)

metadata_url = (
    "https://raw.githubusercontent.com/mlmed/torchxrayvision/"
    "master/torchxrayvision/data/Data_Entry_2017_v2020.csv.gz"
)
with urllib.request.urlopen(metadata_url) as response:
    metadata = gzip.decompress(response.read())

Path("/content/xray_pilot/Data_Entry_2017.csv").write_bytes(metadata)
print(f"Ready: {len(selected)} X-rays and the metadata.")
```

## What still needs to be built and verified

- Choose and document a lung-segmentation method and generate matching binary masks for the sample. Each mask must have the same filename and pixel dimensions as its image, with zero for background and nonzero for lung. Review examples for quality. No mask generation is implemented yet.
- Connect the temporary Colab image, metadata, and mask paths to the existing training notebook or its command-line interface. The notebook currently expects files under a repository copy on Google Drive. Its default preparation limit is 5,000, so use `--limit 500` for this first sample.
- Verify each patient-level split has positive and negative examples of every label. The code stops if a split has only one class. Record label counts and revisit the sampling plan if necessary.
- Run the real-data pilot, check the results, and save checkpoints, the manifest, and reports to persistent storage such as Google Drive. Colab's `/content` files disappear when the runtime ends. Keep dataset terms and fair rules in mind when sharing medical images.

If you want a coding assistant to help, ask it to read this file and continue from the current status. Each teammate should commit and push their work so others can see it. Local hooks can update a generated `CHANGELOG.md` after Git commits, and GitHub Actions generates a changelog artifact on pushes. Changes in a Colab session or on a computer are not automatically pushed to GitHub.
