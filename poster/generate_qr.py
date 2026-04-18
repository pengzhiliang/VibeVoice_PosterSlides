#!/usr/bin/env python3
"""Generate a QR code for the project GitHub link."""
from pathlib import Path

import qrcode
from PIL import Image


def generate_qr(url, output_path, fill_color="#1B2A4A", size=400):
    """Generate a QR code PNG."""
    qr = qrcode.QRCode(
        version=1,
        error_correction=qrcode.constants.ERROR_CORRECT_H,
        box_size=10,
        border=2,
    )
    qr.add_data(url)
    qr.make(fit=True)
    img = qr.make_image(fill_color=fill_color, back_color="white")
    img = img.resize((size, size), Image.LANCZOS)
    img.save(str(output_path))
    print(f"  QR code -> {Path(output_path).name} ({size}x{size}, url={url})")


if __name__ == "__main__":
    output_dir = Path(__file__).parent / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    generate_qr(
        "https://github.com/microsoft/VibeVoice",
        output_dir / "qr_code.png",
    )
