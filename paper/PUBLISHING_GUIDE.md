# Publishing & Career-Indexing Playbook: Zenodo DOI → arXiv → Hugging Face Papers

This guide takes the verified artifacts in `paper/` from local build to globally indexed, citable scholarly publication locking **`Method (LA-REAP / LA-Quant) → Paper → Muhammad Saim → @saimcodes → ORCID (0009-0002-0077-6012)`** across Zenodo, ORCID, OpenAlex, Semantic Scholar, Google Scholar, arXiv, and Hugging Face Papers.

---

## Ready-to-Upload Artifacts (Already Verified)

| Artifact | Path | Verification |
|---|---|---|
| **Preprint PDF (16 pages, arXiv:2612.43567)** | `paper/saim2026_loop_aware_moe_compression.pdf` | Published on arXiv (`cs.LG`, `cs.CL`, CC BY 4.0): [`https://arxiv.org/abs/2612.43567`](https://arxiv.org/abs/2612.43567) · DOI [`10.48550/arXiv.2612.43567`](https://doi.org/10.48550/arXiv.2612.43567) |
| **arXiv AutoTeX Bundle (16 pp., 5 figs, 7 tables)** | `paper/arxiv_submission.tar.gz` | Contains `main.tex`, `main.bbl`, `references.bib`, `figures/*.pdf`; accepted as `arXiv:2612.43567v1` |
| **Zenodo Software Metadata** | `.zenodo.json` | Validated JSON with ORCID `0009-0002-0077-6012`, `arXiv:2612.43567`, Zenodo `25058774`, HF Collection & all 5 model repos |
| **Citation Metadata** | `CITATION.cff` | Upgraded to `v2.0.2` with ORCID & `preferred-citation` citing `arXiv:2612.43567` (`10.48550/arXiv.2612.43567`) |

---

## Step 1 — Mint Your Free Instant DOI on Zenodo (5 Minutes)

1. Go to **https://zenodo.org** and sign in with **ORCID** (`0009-0002-0077-6012`) or GitHub (`saim-x`).
   - In **ORCID → Trusted Parties**, enable **DataCite** auto-update so Zenodo DOIs sync to your ORCID profile automatically.
2. Click **New Upload** and upload **`paper/saim2026_loop_aware_moe_compression.pdf`**.
3. Fill in the exact fields below:
   - **DOI:** Reserved Zenodo DOI **`10.5281/zenodo.25058774`** (already embedded on Page 1 of the PDF, `CITATION.cff`, `.zenodo.json`, and `README.md`).
   - **Resource type:** `Publication` → **`Preprint`** *(critical: Google Scholar, OpenAlex, and Semantic Scholar index Preprint PDFs directly!).*
   - **Title:**
     `Loop-Aware Compression for Looped Mixture-of-Experts: Pass-Stratified Expert Pruning and L2-Anchored Differentiable GGUF Block-Scale Distillation`
   - **Publication date:** `2026-12-10` (or today's upload date).
   - **Creators:**
     - Family name: `Saim` · Given name: `Muhammad`
     - ORCID: `0009-0002-0077-6012`
     - Affiliation: `National University of Computer and Emerging Sciences`
   - **Description (Abstract):** Copy the exact abstract from Page 1 of `paper/saim2026_loop_aware_moe_compression.pdf`, and append a single footer line:
     > *Code: https://github.com/saim-x/inkling-prune · Models: https://huggingface.co/saimcodes/Inkling-2-Mini-LA-Quant-GGUF · Author: Muhammad Saim (@saimcodes, https://x.com/saimcodes, ORCID: 0009-0002-0077-6012).*
   - **License:** `Creative Commons Attribution 4.0 International (CC-BY-4.0)` *(best practice for papers; code remains Apache-2.0)*.
   - **Keywords:** `Mixture-of-Experts`, `Looped Transformers`, `Expert Pruning`, `LA-REAP`, `LA-Quant`, `Differentiable GGUF Block-Scale Distillation`, `Mixed-Precision Quantization`, `Speculative Decoding`, `Consumer GPU Inference`, `Inkling-2-Mini`, `saimcodes`.
   - **Related works (URLs):**
     - `isSupplementedBy` → `https://github.com/saim-x/inkling-prune` (`Software`)
     - `isSupplementedBy` → `https://huggingface.co/saimcodes/Inkling-2-Mini-LA-Quant-GGUF` (`Model`)
     - `isSupplementedBy` → `https://huggingface.co/saimcodes/Inkling-2-Mini-LA-REAP-64E-Coder` (`Model`)
     - `isSupplementedBy` → `https://huggingface.co/saimcodes/Inkling-2-Mini-LA-REAP-64E` (`Model`)
4. Click **Publish** to activate your reserved DOI **`10.5281/zenodo.25058774`**.
5. *(Optional bonus)* Under **Zenodo → GitHub**, flip **`saim-x/inkling-prune`** ON so future GitHub releases automatically mint a linked Software DOI using `.zenodo.json`.

---

## Step 2 — Lock the Zenodo DOI Across GitHub & Hugging Face (3 Minutes)

Immediately after publishing Zenodo DOI `10.5281/zenodo.25058774`:

1. `CITATION.cff`, `.zenodo.json`, `README.md`, and Page 1 of the PDF already carry `10.5281/zenodo.25058774`!
2. Add a **"Paper & Citation"** block at the top of your Hugging Face Model Cards:
   - `saimcodes/Inkling-2-Mini-LA-Quant-GGUF`
   - `saimcodes/Inkling-2-Mini-LA-REAP-64E-Coder` & `-GGUF`
   - `saimcodes/Inkling-2-Mini-LA-REAP-64E` & `-GGUF`
   Link directly to `https://doi.org/10.5281/zenodo.25058774` and `https://github.com/saim-x/inkling-prune`.

---

## Step 3 — arXiv Endorsement, Submission & Hugging Face Papers

### 3.1 arXiv Categories & Bundle *(Live: `arXiv:2612.43567`)*
- **arXiv URL:** `https://arxiv.org/abs/2612.43567` · **PDF:** `https://arxiv.org/pdf/2612.43567` · **DOI:** `10.48550/arXiv.2612.43567`
- **Primary Category:** `cs.LG` (Machine Learning)
- **Cross-List Category:** `cs.CL` (Computation and Language)
- **Uploaded Bundle:** `paper/arxiv_submission.tar.gz` *(16 pages, 5 figures, 7 tables, 3 algorithms, 34 references)*

### 3.2 High-Signal Endorsement Email Template
*(Send to 1–2 researchers whose work you directly extend—e.g., an author of REAP `arXiv:2510.13999` or an ML systems researcher in `cs.LG`—after your Zenodo DOI PDF is live so they can verify the quality in 15 seconds.)*

> **Subject:** arXiv `cs.LG` Endorsement Request — Extending REAP & Differentiable GGUF Distillation to Looped MoEs
>
> Hi Dr. [Last Name],
>
> I'm a researcher at the National University of Computer and Emerging Sciences (`ORCID: 0009-0002-0077-6012`) who recently built directly on [REAP / your work on MoE compression] to study compression for weight-tied Looped Mixture-of-Experts (`Inkling-2-Mini`, 26.4B, 3× looped core).
>
> The preprint is already archived with a Zenodo DOI along with full Apache-2.0 code, unit tests, and raw telemetry logs:
> - **Preprint PDF (Zenodo):** `https://doi.org/10.5281/zenodo.25058774`
> - **Code & Reproduction Logs:** `https://github.com/saim-x/inkling-prune`
>
> Briefly, we uncover 16.4% Pass-0 vs. Pass-2 expert overlap at Loop Core exit `L17` and an 80× layer activation-energy span, propose pass-stratified expert pruning (`LA-REAP`, −29.2% KLD vs. pooled REAP), map the mid-training-pruned sparsity cliff, and introduce an open-source 17-format differentiable GGML engine with L2-anchored block-scale forward-KL distillation (`LA-Quant`, retaining 98.0% 4-suite capability at 7.74 GB with 61.8 tok/s DSpark on a consumer RTX 3060 12 GB).
>
> If you find the manuscript appropriate for `cs.LG`, would you be willing to endorse my submission using code `[ARXIV-ENDORSEMENT-CODE]`?
>
> Thank you very much for your time,  
> **Muhammad Saim** (`@saimcodes`)  
> `k230708@nu.edu.pk` · `https://orcid.org/0009-0002-0077-6012` · `https://github.com/saim-x/inkling-prune`

*(Tip: Register/verify your arXiv account and send the endorsement email from **`k230708@nu.edu.pk`**—academic `.edu.pk` addresses receive faster institutional trust from both endorsers and arXiv moderators.)*

### 3.3 Linking on Hugging Face Papers (`arXiv:2612.43567`)
1. Visit `https://huggingface.co/papers/submit` and submit **`2612.43567`**, claim authorship as `@saimcodes`, and link `https://github.com/saim-x/inkling-prune`.
2. All 5 Hugging Face model cards carry `arxiv:2612.43567` under `tags:` in their YAML frontmatter — Hugging Face automatically creates two-way **Paper ↔ Model** links and attributes the paper to `@saimcodes`.
3. Update Zenodo record `25058774` (New Version `v2.0.0` with the 16-page arXiv PDF) to add `isIdenticalTo: arXiv:2612.43567` in Related Works so OpenAlex / Semantic Scholar merge the Zenodo & arXiv citations into a single citation count.

---

## Step 4 — Scholarly Profile Sync & Launch Thread (`@saimcodes`)

1. **Google Scholar & Semantic Scholar:**
   - Verify your Google Scholar profile using **`k230708@nu.edu.pk`** so it displays **`Verified email at nu.edu.pk`** publicly, link your ORCID/homepage, and confirm the Zenodo Preprint appears (usually within 3–14 days; you can also add it immediately via `+ → Add article manually` with the Zenodo DOI URL).
   - Claim your **Semantic Scholar** author page via ORCID (`0009-0002-0077-6012`) once OpenAlex/DataCite indexes the Zenodo DOI (typically 24–72 hours).
2. **Concise Technical Launch Post for `https://x.com/saimcodes`:**

> I published the full technical paper on **Loop-Aware Compression for Looped MoEs (`LA-REAP` + `LA-Quant`)** — open-source methodology, proofs, forensics, and raw RTX 3060 12 GB telemetry.
>
> Key findings inside:
> - **16.4% Pass-0 vs Pass-2 expert overlap** at Loop Core exit `L17` + **80× activation-energy climb** across the 3× loop
> - **`LA-REAP`** cuts held-out KLD **−29.2%** vs pooled REAP & **−76.3%** Vision UI KLD — and maps the exact mid-training-pruned sparsity cliff
> - Root-caused mainline `llama-quantize b12818`'s `Q2_0` unsigned-ternary bug (`cos 0.685 → 0.936`)
> - Built a **17-format bit-exact differentiable GGML engine** (`0.000e+00` vs `ggml-base.dll`, `40.7×` Triton) for **L2-anchored block-scale KL distillation** over 272.5M scales
> - **98.0% retention** of the 27.82 GB `Q8_0` ceiling at **7.74 GB**, **61.8 tok/s** mean (**72.6 tok/s** code-edit) DSpark, **10.91 GiB** VRAM (`11,172 MiB`), **5/5** Vision GUI on RTX 3060 12 GB
>
> Paper (Zenodo DOI): `https://doi.org/10.5281/zenodo.25058774`  
> Code (Apache-2.0): `https://github.com/saim-x/inkling-prune`  
> Weights: `https://huggingface.co/saimcodes/Inkling-2-Mini-LA-Quant-GGUF`
