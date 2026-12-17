import os
import struct
import tempfile
import zlib


def png_bytes(w=64, h=48):
    raw = b"".join(b"\x00" + bytes([1, 2, 3]) * w for _ in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def make_folder(extra=None):
    d = os.path.realpath(tempfile.mkdtemp(prefix="mmrag-"))
    files = {
        "guide.md": "# Guide\n\nRefunds are issued within 14 days.\n\n## Hours\n\nWe open at 7am.\n\n![Store front](img/front.png)\n",
        "data/sales.csv": "month,units,revenue\nJan,10,100\nFeb,20,250\nMar,30,420\n",
        "img/front.png": png_bytes(),
        "img/chart.svg": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 100"><title>Revenue chart</title><desc>Bars by month</desc><script>alert(1)</script></svg>',
        "img/chart.caption.txt": "A bar chart of monthly revenue.",
        "config.txt": "api_key = 'AKIAABCDEFGHIJKLMNOP'\nnotes: public\n",
        ".env": "SECRET=nope\n",
        "node_modules/x/readme.md": "# junk\ninvoice\n",
        "bin/tool.exe": "binary",
    }
    for rel, data in (extra or {}).items():
        files[rel] = data
    for rel, data in files.items():
        full = os.path.join(d, rel)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "wb") as f:
            f.write(data if isinstance(data, bytes) else data.encode())
    return d
