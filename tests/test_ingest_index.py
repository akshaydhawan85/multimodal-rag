import os
import unittest

from mmrag.index import Index, analyze, stem, vectorize, cosine
from mmrag.ingest import chunk_text, html_to_text, image_info, ingest_folder, table_chunks

from .helpers import make_folder, png_bytes


class Chunking(unittest.TestCase):
    def test_headings_split_and_line_ranges_are_exact(self):
        parts = chunk_text("# A\nx\n## B\ny\nz\n")
        self.assertEqual([(a, b, h) for a, b, h, _ in parts], [(1, 2, "A"), (3, 5, "B")])

    def test_long_text_splits_and_empty_is_empty(self):
        text = "\n\n".join(f"paragraph {i} " + "word " * 60 for i in range(10))
        parts = chunk_text(text)
        self.assertGreater(len(parts), 3)
        self.assertTrue(all(len(b) < 1600 for *_, b in parts))
        self.assertEqual(chunk_text(""), [])
        self.assertEqual(chunk_text("\n\n  \n"), [])

    def test_single_giant_line_is_cut(self):
        self.assertGreater(len(chunk_text("x" * 5000)), 3)

    def test_html_text_ignores_scripts_and_reports_images(self):
        text, title, imgs = html_to_text("<title>T</title><h1>Head</h1><p>Hello</p><script>evil()</script><img src='a.png' alt='A'>")
        self.assertIn("Hello", text)
        self.assertNotIn("evil", text)
        self.assertEqual((title, imgs), ("T", [("a.png", "A")]))


class Tables(unittest.TestCase):
    def test_schema_statistics_and_row_groups(self):
        title, parts, info = table_chunks("s.csv", "a,b\n1,x\n2,y\n3,x\n4,y\n5,x\n6,y\n", ",")
        self.assertEqual(info["rows"], 6)
        self.assertIn("a (numeric, min 1, max 6, mean 3.5)", parts[0][1])
        self.assertIn("b (text, 2 distinct)", parts[0][1])
        self.assertEqual([p[0] for p in parts[1:]], ["rows 1-5", "rows 6-6"])
        self.assertIn("a: 1; b: x", parts[1][1])

    def test_ragged_blank_and_empty(self):
        _, parts, _ = table_chunks("s.csv", "a,b\n\n1\n2,3,4\n", ",")
        self.assertEqual(len(parts), 2)
        self.assertEqual(table_chunks("e.csv", "", ",")[1], [])

    def test_tsv_and_quoted_cells(self):
        _, parts, _ = table_chunks("t.tsv", 'a\tb\n"x, y"\t2\n', "\t")
        self.assertIn("a: x, y", parts[1][1])


class Images(unittest.TestCase):
    def test_png_gif_jpeg_webp_svg_dimensions(self):
        self.assertEqual(image_info("a.png", png_bytes(10, 20))[:3], ("png", 10, 20))
        self.assertEqual(image_info("a.gif", b"GIF89a" + (30).to_bytes(2, "little") + (40).to_bytes(2, "little"))[1:3], (30, 40))
        jpeg = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00" + b"\xff\xc0\x00\x11\x08" + (50).to_bytes(2, "big") + (60).to_bytes(2, "big") + b"\x03" + b"\x00" * 9
        self.assertEqual(image_info("a.jpg", jpeg)[1:3], (60, 50))
        webp = b"RIFF\x00\x00\x00\x00WEBPVP8X" + b"\x0a\x00\x00\x00" + b"\x00" * 4 + (99).to_bytes(3, "little") + (49).to_bytes(3, "little")
        self.assertEqual(image_info("a.webp", webp)[1:3], (100, 50))
        svg = '<svg width="320" height="180"><title>T</title><desc>D</desc><text>Hi</text></svg>'
        fmt, w, h, text = image_info("a.svg", b"", svg)
        self.assertEqual((fmt, w, h, text), ("svg", 320, 180, "T D Hi"))

    def test_garbage_never_raises(self):
        for blob in (b"", b"\x89PNG\r\n\x1a\n", b"\xff\xd8", b"RIFF\x00\x00\x00\x00WEBPVP8X", b"GIF89a"):
            image_info("x.bin", blob)


class Folder(unittest.TestCase):
    def setUp(self):
        self.root = make_folder()
        self.res = ingest_folder(self.root)
        self.by_path = {d.path: d for d in self.res.docs}

    def test_what_is_and_is_not_ingested(self):
        self.assertEqual(set(self.by_path), {"guide.md", "data/sales.csv", "img/front.png", "img/chart.svg", "config.txt"})
        self.assertEqual(self.res.skipped_secret, 1)
        self.assertNotIn("img/chart.caption.txt", self.by_path)       # sidecar is attached to its image, not a document
        self.assertFalse(any("node_modules" in p for p in self.by_path))

    def test_secrets_redacted_before_storage(self):
        text = " ".join(c.text for c in self.res.chunks)
        self.assertNotIn("AKIAABCDEFGHIJKLMNOP", text)
        self.assertEqual(self.res.redactions, 1)

    def test_image_text_comes_from_alt_sidecar_and_svg(self):
        front = next(c for c in self.res.chunks if c.path == "img/front.png")
        self.assertIn("Store front", front.text)
        self.assertIn("64x48", front.text)
        chart = next(c for c in self.res.chunks if c.path == "img/chart.svg")
        self.assertIn("A bar chart of monthly revenue.", chart.text)
        self.assertIn("Revenue chart", chart.text)
        self.assertNotIn("alert", chart.text)                         # <script> is not text
        self.assertEqual(self.by_path["img/chart.svg"].meta["caption"], "sidecar")

    def test_captioner_only_used_without_sidecar_and_failures_are_contained(self):
        seen = []
        res = ingest_folder(self.root, captioner=lambda data, mime: seen.append(mime) or "auto text")
        self.assertEqual(seen, ["image/png"])
        front = next(c for c in res.chunks if c.path == "img/front.png")
        self.assertIn("auto text", front.text)
        self.assertEqual(next(d for d in res.docs if d.path == "img/front.png").meta["caption"], "model")

        def boom(data, mime):
            raise RuntimeError("vision down")
        res = ingest_folder(self.root, captioner=boom)
        self.assertEqual(len(res.docs), len(self.res.docs))

    def test_symlinks_are_not_followed(self):
        outside = make_folder({"secret.md": "# outside\nTOP-SECRET-LINK-TARGET\n"})
        os.symlink(os.path.join(outside, "secret.md"), os.path.join(self.root, "link.md"))
        os.symlink(outside, os.path.join(self.root, "linkdir"))
        res = ingest_folder(self.root)
        self.assertNotIn("TOP-SECRET-LINK-TARGET", " ".join(c.text for c in res.chunks))

    def test_images_referenced_outside_the_folder_are_ignored(self):
        outside = make_folder()
        sub = os.path.join(self.root, "docs")
        os.makedirs(sub)
        with open(os.path.join(sub, "x.md"), "w") as f:
            f.write(f"![sneaky]({os.path.join(outside, 'img/front.png')})\n![up](../../x.png)\n")
        res = ingest_folder(sub)
        self.assertEqual([d.modality for d in res.docs], ["text"])


class Retrieval(unittest.TestCase):
    def setUp(self):
        res = ingest_folder(make_folder())
        self.ix = Index()
        for c in res.chunks:
            self.ix.add(c)

    def top(self, q, **kw):
        return [(c.path, c.loc) for _, c, _ in self.ix.search(q, **kw)]

    def test_each_modality_is_reachable(self):
        self.assertEqual(self.top("when are refunds issued")[0], ("guide.md", "lines 1-4"))
        self.assertEqual(self.top("what was the revenue in Feb")[0][0], "data/sales.csv")
        self.assertIn(("img/chart.svg", "image"), self.top("bar chart of monthly revenue"))

    def test_typo_is_tolerated_by_the_vector_side(self):
        self.assertEqual(self.top("refundz")[0][0], "guide.md")

    def test_modality_filter(self):
        self.assertTrue(all(p.startswith("img/") for p, _ in self.top("revenue", modalities=["image"])))
        self.assertTrue(all(p.endswith(".csv") for p, _ in self.top("revenue", modalities=["table"])))

    def test_no_match_and_stopword_only_queries(self):
        self.assertEqual(self.top("kubernetes ingress controller"), [])
        self.assertEqual(self.top("the of and"), [])
        self.assertEqual(Index().search("anything"), [])

    def test_per_document_cap(self):
        self.assertTrue(len([1 for p, _ in self.top("the guide refunds hours open", k=10) if p == "guide.md"]) <= 2)

    def test_helpers(self):
        self.assertEqual(stem("invoices"), stem("invoice"))
        self.assertEqual(analyze("The camelCaseWord"), ["camel", "case", "word"])
        self.assertAlmostEqual(cosine(vectorize("refund policy"), vectorize("refund policy")), 1.0, places=5)
        self.assertEqual(vectorize(""), {})


if __name__ == "__main__":
    unittest.main()
