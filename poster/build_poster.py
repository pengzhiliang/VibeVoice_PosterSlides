#!/usr/bin/env python3
"""Build VibeVoice ICLR 2026 Oral Poster.

Extracts figures, generates QR code, renders Jinja2 template, and produces PDF.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

from jinja2 import Template

BASE = Path(__file__).parent
ROOT = BASE.parent
ZIP_PATH = ROOT / "_ICLR_26__VibeVoice.zip"

# ============================
# Poster Content
# ============================

CONTENT = dict(
    authors=(
        '<b>Zhiliang Peng</b>, '
        '<b>Jianwei Yu</b>, '
        "<b>Wenhui Wang</b>, <b>Yaoyao Chang</b>, <b>Yutao Sun</b>, <b>Li Dong</b>, "
        "Yi Zhu, Weijiang Xu, Hangbo Bao, Zehua Wang, Shaohan Huang, Yan Xia, "
        'Furu Wei'
    ),
    # ---- Section 1: Motivation & Innovations (combined) ----
    motivation_challenge=(
        "<p>Long-form, multi-speaker conversational audio (podcasts, audiobooks) demands "
        "speaker consistency, natural turn-taking, and expressive cues (breaths, pacing). "
        "Prior systems limited to <b>2 speakers, &lt;10 min</b>; concatenating single-speaker "
        "utterances loses conversational naturalness.</p>"
    ),
    innovations=[
        "<b>7.5 Hz hybrid tokenizers</b> &mdash; decoupled acoustic (&sigma;-VAE) + semantic (ASR), "
        "6&ndash;80&times; more compact than prior codecs",
        "<b>LLM + Diffusion Head</b> &mdash; Qwen2.5 for dialogue flow, diffusion head for "
        "high-fidelity acoustic generation",
        "<b>Podcast data pipeline</b> &mdash; segmentation + diarization + quality filtering; "
        "no speech enhancement preserves expressive cues",
        "<b>90 min, 4 speakers</b> &mdash; zero-shot generation, far beyond MoonCast "
        "(2 speakers, &lt;10 min)",
    ],
    key_stats=[
        {"value": "7.5 Hz", "label": "Frame Rate"},
        {"value": "3.76", "label": "Best MOS"},
        {"value": "90 min", "label": "Max Duration"},
        {"value": "4", "label": "Speakers"},
    ],
    # ---- Section 3: Decoupled Speech Tokenizers ----
    tokenizer_intro=(
        "<p>At 7.5 Hz (3200&times; compression from 24 kHz), a single encoder cannot "
        "balance acoustic fidelity and semantic understanding. "
        "Coupled tokenizer improves WER (6.22&rarr;3.55) but speaker similarity collapses "
        "(0.68&rarr;0.45). <b>Decoupled hybrid achieves the best balance: WER 1.84, SIM-O 0.64.</b></p>"
    ),
    tokenizer_acoustic=(
        "<b>Acoustic (&sigma;-VAE):</b> encoder-decoder ~340M params, continuous latent space, "
        "trained with DAC discriminator. PESQ 3.068, UTMOS 4.181 at 7.5 Hz."
    ),
    tokenizer_semantic=(
        "<b>Semantic (ASR proxy):</b> mirrors acoustic encoder architecture, trained on ASR task "
        "for content-centric features. Decoder discarded after training."
    ),
    tokenizer_equation=(
        "$\\mu = \\mathrm{Enc}_\\phi(\\mathbf{x}),\\quad "
        "z = \\mu + \\sigma \\odot \\epsilon,\\quad "
        "\\epsilon \\sim \\mathcal{N}(0, I),\\quad "
        "\\color{#C0392B}{\\sigma \\sim \\mathcal{N}(0,\\, C_\\sigma)}$"
        "<br><span style='font-size:0.8em; font-family:var(--font-body); color:#5A5A5A;'>"
        "Unlike standard VAE where &sigma; is learned, &sigma;-VAE samples from a fixed prior &mdash; preventing variance collapse in AR generation.</span>"
    ),
    arch_caption=(
        "Voice prompts + text scripts &rarr; LLM with hybrid context &rarr; "
        "Diffusion Head generates acoustic tokens &rarr; decoder synthesizes waveform."
    ),
    arch_text=(
        "<p>VibeVoice uses an LLM backbone with <b>Next-Token Diffusion</b> "
        "for audio generation. At each autoregressive step, "
        "the LLM reads text + previous audio context, then a lightweight diffusion head "
        "generates the next continuous audio token &mdash; decoded into waveform by the acoustic decoder.</p>"
    ),
    # ---- Next-Token Diffusion Explainer ----
    ntd_intro=(
        "<p>Standard LLMs predict the next <i>word</i> via softmax over a vocabulary. "
        "But audio lives in <b>continuous space</b> &mdash; there is no dictionary to choose from. "
        "VibeVoice replaces softmax with a <b>diffusion head</b>: a small network (4 layers, ~123M params) "
        "that iteratively shapes random noise into an audio token, guided by the LLM&rsquo;s hidden state.</p>"
    ),
    ntd_train_eq=(
        "<b>Train:</b>&nbsp; "
        "$\\mathcal{L}_{\\text{Diff}} = \\mathbb{E}\\left\\|\\epsilon - "
        "\\epsilon_\\theta\\!(z_a^{(t)},\\, t,\\, h_i)\\right\\|^2$"
        "&nbsp;&nbsp;<span style='color:#5A5A5A; font-size:0.85em;'>"
        "&larr; predict the noise added to clean token</span>"
    ),
    ntd_infer_eq=(
        "<b>Infer (CFG):</b>&nbsp; "
        "$\\hat{\\epsilon} = \\epsilon_{\\text{uncond}} + w \\cdot "
        "(\\epsilon_{\\text{cond}} - \\epsilon_{\\text{uncond}})$"
        "&nbsp;&nbsp;<span style='color:#5A5A5A; font-size:0.85em;'>"
        "&larr; amplify LLM conditioning (w=1.3)</span>"
    ),
    ntd_why=(
        "<p>The Transformer runs <b>once</b> per token; only the tiny diffusion head "
        "iterates. "
        "Critically, <b>&sigma;-VAE enables Next-Token Diffusion</b>: standard VAE&rsquo;s learned variance collapses to near-zero, "
        "leaving no room for generation error. &sigma;-VAE enforces a fixed variance "
        "$\\color{#C0392B}{\\sigma \\sim \\mathcal{N}(0,\\, C_\\sigma)}$, "
        "creating a <b>tolerance zone</b> in latent space that absorbs the inevitable error accumulation "
        "from autoregressive generation &mdash; enabling stable synthesis over 90 minutes.</p>"
    ),
    # ---- Commented out: Training & Data Pipeline ----
    # pipeline_intro=(
    #     "Auto annotation for long-form podcast data. <b>No speech enhancement</b> — preserves expressive cues."
    # ),
    # training_text=(
    #     "<p>Curriculum 4K&rarr;65K tokens, 110K steps, ~80B podcast tokens. 1.5B: 170h / 64 MI300X.</p>"
    # ),
    # pipeline_steps=[...],
    # ---- Commented out: Tokenizer Reconstruction ----
    # reconstruction_text="7.5 Hz with 3200x compression...",
    # recon_table=[...],
    ablation_text="Optimal config: <b>CFG 1.25, 10 DDPM steps</b> (WER 1.55). SIM-O peaks at 5 steps across all CFG scales.",
    results_intro="VibeVoice-Eval benchmark: 108 podcast samples (1&ndash;30 min). Subjective: 24 annotators, ~6h audio.",
    results_table=[
        {"model": "SesameAI-CSM", "real": 2.89, "rich": 3.03, "pref": 2.75,
         "wer": "2.66", "sim": "0.685", "highlight": False},
        {"model": "Higgs Audio V2", "real": 2.95, "rich": 3.19, "pref": 2.83,
         "wer": "5.94", "sim": "0.543", "highlight": False},
        {"model": "ElevenLabs v3&alpha;", "real": 3.34, "rich": 3.48, "pref": 3.38,
         "wer": "2.39", "sim": "0.623", "highlight": False},
        {"model": "Gemini 2.5 Pro", "real": 3.55, "rich": 3.78, "pref": 3.65,
         "wer": "1.73", "sim": "&ndash;", "highlight": False},
        {"model": "VibeVoice-1.5B", "real": 3.59, "rich": 3.59, "pref": 3.44,
         "wer": "1.11", "sim": "0.548", "highlight": True},
        {"model": "VibeVoice-7B", "real": 3.71, "rich": 3.81, "pref": 3.75,
         "wer": "1.29", "sim": "0.692", "highlight": True},
    ],
    scalability_table=[
        {"model": "CosyVoice2 (concat)", "wer_s": "4.27", "sim_s": "0.73", "wer_l": "4.95", "sim_l": "0.74",
         "highlight": False, "best_wer_s": False, "best_sim_s": False,
         "best_wer_l": False, "best_sim_l": False},
        {"model": "MoonCast", "wer_s": "10.4", "sim_s": "0.55", "wer_l": "crashes &dagger;", "sim_l": "&ndash;",
         "highlight": False, "best_wer_s": False, "best_sim_s": False,
         "best_wer_l": False, "best_sim_l": False},
        {"model": "<b>VibeVoice-1.5B</b>", "wer_s": "2.11", "sim_s": "0.59", "wer_l": "1.55", "sim_l": "0.59",
         "highlight": True, "best_wer_s": False, "best_sim_s": False,
         "best_wer_l": False, "best_sim_l": False},
        {"model": "<b>VibeVoice-7B</b>", "wer_s": "<b>0.66</b>", "sim_s": "<b>0.75</b>",
         "wer_l": "<b>1.24</b>", "sim_l": "<b>0.75</b>",
         "highlight": True, "best_wer_s": True, "best_sim_s": True,
         "best_wer_l": True, "best_sim_l": True},
    ],
    scalability_callout=(
        "VibeVoice supports up to <span class='callout-number'>90 min</span> duration with "
        "<span class='callout-number'>4</span> distinct speakers &mdash; "
        "MoonCast is limited to 2 speakers and crashes on long-form (&gt;12 min) generation."
    ),
    reconstruction_text="7.5 Hz with 3200&times; compression. Continuous &sigma;-VAE achieves best PESQ and UTMOS on LibriTTS test-clean.",
    recon_table=[
        {"model": "Encodec", "nq": "8", "rate": "600",
         "pesq": "2.72", "utmos": "3.04",
         "highlight": False, "best_pesq": False, "best_utmos": False},
        {"model": "DAC", "nq": "4", "rate": "400",
         "pesq": "2.738", "utmos": "3.433",
         "highlight": False, "best_pesq": False, "best_utmos": False},
        {"model": "WavTokenizer", "nq": "1", "rate": "75",
         "pesq": "2.373", "utmos": "4.049",
         "highlight": False, "best_pesq": False, "best_utmos": False},
        {"model": "<b>Ours (Acoustic)</b>", "nq": "N/A", "rate": "7.5",
         "pesq": "<b>3.068</b>", "utmos": "<b>4.181</b>",
         "highlight": True, "best_pesq": True, "best_utmos": True},
    ],
    conclusion_text=(
        "<p><b>VibeVoice</b>: zero-shot, long-form, multi-speaker podcast generation. "
        "7.5 Hz tokenizers + LLM next-token diffusion → SOTA on subjective and objective metrics. "
        "<b>90 min, 4 speakers.</b></p>"
    ),
    # Star history SVG data (pre-computed coordinates for inline SVG)
    star_polyline=(
        "21.9,87.8 23.4,83.8 24.1,79.7 27.0,75.5 33.6,71.4 "
        "97.5,67.2 99.0,63.1 99.8,59.0 101.2,54.8 112.9,50.6 "
        "132.8,46.5 148.9,42.3 179.8,38.2 181.2,34.0 181.2,29.9 "
        "182.0,25.8 182.8,21.6 184.9,17.5 188.6,13.3 193.8,9.2"
    ),
    star_area=(
        "21.9,88 21.9,87.8 23.4,83.8 24.1,79.7 27.0,75.5 33.6,71.4 "
        "97.5,67.2 99.0,63.1 99.8,59.0 101.2,54.8 112.9,50.6 "
        "132.8,46.5 148.9,42.3 179.8,38.2 181.2,34.0 181.2,29.9 "
        "182.0,25.8 182.8,21.6 184.9,17.5 188.6,13.3 193.8,9.2 193.8,88"
    ),
)


def build_html():
    """Render the Jinja2 template with poster content."""
    template_path = BASE / "template.html"
    template = Template(template_path.read_text())
    return template.render(**CONTENT)


def copy_assets(output_dir):
    """Copy CSS and figures to the output directory."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Copy CSS
    shutil.copy(BASE / "poster.css", output_dir / "poster.css")

    # Copy figures
    out_figures = output_dir / "figures"
    if out_figures.exists():
        shutil.rmtree(out_figures)
    shutil.copytree(BASE / "figures", out_figures)


def render_pdf(html_path, pdf_path):
    """Render HTML to PDF using Chrome headless."""
    abs_html = os.path.abspath(html_path)
    abs_pdf = os.path.abspath(pdf_path)

    cmd = [
        "google-chrome",
        "--headless",
        "--disable-gpu",
        "--no-sandbox",
        "--disable-software-rasterizer",
        f"--print-to-pdf={abs_pdf}",
        "--print-to-pdf-no-header",
        f"file://{abs_html}",
    ]

    print(f"  Rendering PDF with Chrome headless...")
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)

    if not os.path.exists(abs_pdf):
        print(f"  ERROR: Chrome PDF generation failed!")
        print(f"  stdout: {result.stdout}")
        print(f"  stderr: {result.stderr}")
        sys.exit(1)

    size_mb = os.path.getsize(abs_pdf) / (1024 * 1024)
    print(f"  PDF generated: {abs_pdf} ({size_mb:.1f} MB)")

    # Verify dimensions with PyMuPDF
    try:
        import fitz
        doc = fitz.open(abs_pdf)
        page = doc[0]
        w_in = page.rect.width / 72
        h_in = page.rect.height / 72
        print(f"  PDF dimensions: {w_in:.1f} x {h_in:.1f} inches")
        doc.close()
    except Exception as e:
        print(f"  Warning: Could not verify PDF dimensions: {e}")


def main():
    print("=" * 60)
    print("Building VibeVoice ICLR 2026 Oral Poster")
    print("=" * 60)

    # Step 1: Extract figures
    print("\n[1/4] Extracting figures...")
    from extract_figures import extract_all
    extract_all(ZIP_PATH, BASE / "figures")

    # Step 2: Generate QR code
    print("\n[2/4] Generating QR code...")
    from generate_qr import generate_qr
    generate_qr(
        "https://github.com/microsoft/VibeVoice",
        BASE / "figures" / "qr_code.png",
    )

    # Step 3: Render HTML
    print("\n[3/4] Rendering HTML template...")
    output_dir = BASE / "output"
    copy_assets(output_dir)
    html = build_html()
    html_path = output_dir / "poster.html"
    html_path.write_text(html)
    print(f"  HTML written to: {html_path}")
    print(f"  Preview in browser: file://{html_path.resolve()}")

    # Step 4: Render PDF
    print("\n[4/4] Rendering PDF...")
    pdf_path = output_dir / "poster.pdf"
    render_pdf(html_path, pdf_path)

    print("\n" + "=" * 60)
    print("DONE!")
    print(f"  HTML: {html_path}")
    print(f"  PDF:  {pdf_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
