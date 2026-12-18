# Decoder Margins Predict MBRS Failures and Guide Audits Under Repeated JPEG Recompression

This repository distributes the code and numerical measurements for predicting whole-message MBRS decoding failures before the final JPEG recompression. We measured Brier loss and the number of failures detected at a fixed audit quota on 160,000 requests from COCO and Open Images. A separate analysis compared policies under a fixed time budget.

## Download

[Download MBRS_reproduction.zip](https://github.com/Michael-John-73/DMMFPA/releases/download/v1.0.0/MBRS_reproduction.zip) from [release v1.0.0](https://github.com/Michael-John-73/DMMFPA/releases/tag/v1.0.0).

File size: 116,281,680 bytes. SHA-256:

```text
d7d022c2ea3806b96c6096e27d0d843203c43ae911be248e6c1eb896ab2cd66f
```

## Package contents

| File or directory | Contents |
|---|---|
| `reproduce.py` and the Python modules | Reconstruct scores, ranks, selections, and paired results |
| `data/` | Recorded features and decoder measurements, frozen recurrent weights, and evaluation outcomes |
| `evidence/` | Reference summaries, protocol details, and aggregate checks |
| `README.md` and `DATA.md` inside the archive | Commands, data schema, and interpretation of the verification reports |
| `SHA256SUMS` | SHA-256 hashes for package files |

## Reproduce the analysis

From the extracted directory, run:

```powershell
python -m pip install -r requirements.txt
python -I -B -X utf8 reproduce.py --engine portable --out ../results-portable
```

We verified the portable calculation with Python 3.12 and NumPy 2.3.5. The output reports 18 matching rank digests and decisions for 32 contrasts, including 24 confirmatory contrasts and eight descriptive estimates. The archive README documents the optional CUDA mode and the distinction between fresh NumPy output and the primary portable calculation.

The calculation starts from recorded measurements. The package excludes source images, reference payloads, private access logs, and original identifiers. It does not regenerate images, retrain the neural networks, or collect new runtime measurements.
