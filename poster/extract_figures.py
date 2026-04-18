#!/usr/bin/env python3
"""Extract figures from the LaTeX source ZIP and convert PDF figures to PNG."""
import zipfile
import io
import shutil
from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image


FIGURE_MAP = {
    "figure/vv_fig1.pdf": ("fig1_architecture.png", 400),
    "figure/tokenizer.pdf": ("fig2_tokenizer.png", 350),
    "figure/wer_whisper_heatmap.pdf": ("fig3a_wer_heatmap.png", 300),
    "figure/simo_similarity_heatmap.pdf": ("fig3b_simo_heatmap.png", 300),
    "figure/coupled_tokenizer.pdf": ("fig_coupled_tokenizer.png", 300),
}

PNG_COPY_MAP = {
    "figure/Annotation_interefance.png": "fig_data_pipeline.png",
}


def extract_pdf_figure(zip_file, zip_entry, output_path, dpi=300):
    """Render a PDF figure from inside a ZIP to a high-res PNG."""
    pdf_data = zip_file.read(zip_entry)
    doc = fitz.open(stream=pdf_data, filetype="pdf")
    page = doc[0]
    pix = page.get_pixmap(dpi=dpi, alpha=True)
    img = Image.frombytes("RGBA", [pix.width, pix.height], pix.samples)
    bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
    bg.paste(img, mask=img)
    bg.convert("RGB").save(str(output_path), "PNG", optimize=True)
    doc.close()
    print(f"  Extracted {zip_entry} -> {output_path.name} ({pix.width}x{pix.height} @ {dpi} DPI)")


def extract_png_figure(zip_file, zip_entry, output_path):
    """Copy a PNG figure from inside the ZIP."""
    png_data = zip_file.read(zip_entry)
    with open(output_path, "wb") as f:
        f.write(png_data)
    img = Image.open(output_path)
    print(f"  Copied {zip_entry} -> {output_path.name} ({img.width}x{img.height})")


def extract_all(zip_path, output_dir):
    """Extract all figures from the LaTeX ZIP."""
    zip_path = Path(zip_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Extracting figures from {zip_path.name}...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        for zip_entry, (out_name, dpi) in FIGURE_MAP.items():
            out_path = output_dir / out_name
            extract_pdf_figure(zf, zip_entry, out_path, dpi)

        for zip_entry, out_name in PNG_COPY_MAP.items():
            out_path = output_dir / out_name
            extract_png_figure(zf, zip_entry, out_path)

    print(f"Done! {len(FIGURE_MAP) + len(PNG_COPY_MAP)} figures extracted to {output_dir}/")


if __name__ == "__main__":
    root = Path(__file__).parent.parent
    zip_path = root / "_ICLR_26__VibeVoice.zip"
    output_dir = Path(__file__).parent / "figures"
    extract_all(zip_path, output_dir)
