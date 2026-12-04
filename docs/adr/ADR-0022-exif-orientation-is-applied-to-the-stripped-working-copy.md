# ADR-0022 — EXIF orientation is applied to the stripped working copy before the engine sees it

| Field | Value |
| ----- | ----- |
| Status | Accepted |
| Date | 2026-12-04 |
| Ticket | OP-168 |
| Deciders | openpic-worker-testcase-writer (F5 pins `t_7f50ad18`), review of PR #235 (M1), operator routing of `t_f361b13a` |
| Supersedes | — (an amendment: ADR-0018 D3, ADR-0017 §5, ADR-0018 §Alternatives and ADR-0020 D2 keep their text and are scoped below) |

## Context

A phone writes the pixels the sensor read and the tag that says how to display
them. `ImageOps.exif_transpose` is the one call that turns the first into the
second, and `decode_frame` makes it (`adapters/inference/preprocess.py:87`), so
ADR-0017 §5's "apply EXIF orientation" is honoured **if the tag is still there**.

It is not. ADR-0018 D3 fixes the guard order as byte cap → pixel cap → strip →
decode, and `strip_exif` removes the JPEG `APP1` Exif segment
(`media/guards.py:355`), the PNG `eXIf` chunk and the WebP `EXIF` chunk — the tag
leaves with the block. `decode_image` then hands the engine the stripped working
copy (`media/decode.py:190`, `pipeline/faces.py:141`), whose bytes no longer say
which way is up. Measured on the merged tree: a 32×16 image stored rotated with
`Orientation = 6` is detected and embedded in its stored layout, so the box is
`(4, 4, 8, 8)` instead of the displayed `(20, 4, 8, 8)` and the vector differs
from its physically rotated twin by 1.94e-2.

Two accepted records pull in opposite directions here. ADR-0018 D3 says only the
stripped working copy is decoded, and ADR-0020 D2 says a strip is a byte rewrite
that never parses or re-encodes the pixels. Both remain the right rule for
`strip_exif` itself, and neither can express "the pixels are the displayed ones".
Keeping the tag so the engine can transpose instead contradicts D3 — the strip's
whole point is that no metadata reaches the engine — and it is what the F5 pins
reject (`tests/unit/test_faces_exif_orientation.py`, `assert 3 == 1` on the
orientation tag of the handed bytes).

## Decision

**D1 — the orientation is applied in the media layer, to the stripped pixels, and
the engine still receives bytes.** `decode_image` reads the orientation tag from
the untrusted payload (header and Exif only, no pixel decode), and when the tag is
not `1` and the strip removed it, it opens the **stripped** working copy,
transplants that one tag onto it, runs `ImageOps.exif_transpose` and re-encodes in
the same container. `ImageOps.exif_transpose` covers values 2–8, flips included;
no hand-written rotation table exists. The re-encoded working copy carries no Exif
segment, so `FaceStageEngine.detect(image: bytes)` and `embed_batch(image: bytes,
…)` keep their pinned surface and receive upright, metadata-free bytes.

**D2 — the strip stays a byte rewrite; the rotation is a separate step.**
`strip_exif` is untouched. ADR-0018 §Alternatives' rejection of "re-encode the
pixels to drop the metadata" and ADR-0020 D2 are hereby **scoped to `strip_exif`
itself**: the strip still removes and relocates bytes and never encodes, while
`decode_image` may re-encode afterwards to apply an orientation. The reason
ADR-0018 gave for rejecting an encode inside the strip — it "destroys the original
digest the report and the storage key are built on" — does not apply here: the
original object and its digest are never touched, only the in-memory working copy
the engine reads.

**D3 — a tag the strip leaves in place is left to the decode, so no pixel is
turned twice.** A TIFF `IFD0` keeps `Orientation` (`0x0112` is not in the strip's
removal list), and Pillow 13 applies it in its own TIFF loader
(`TiffImagePlugin.py:1371`, `ImageOps.exif_transpose(in_place=True)`); an AVIF
`Exif` item that survives a strip keeps its tag for `decode_frame`'s
`exif_transpose`. When the working copy still declares the same orientation,
`decode_image` leaves the bytes alone, and the orientation is applied exactly
once, downstream. The rotation step runs only when the strip removed the tag.

**D4 — the amendments, dated 2026-12-04.** Inside this record, and never by
editing the accepted text:

- **ADR-0018 D3** now reads: "only the stripped working copy is handed to the
  engine" — a sanitised, **orientation-applied** working copy. The strip order is
  unchanged; `decode_image` may decode the stripped copy a second time to apply
  the orientation.
- **ADR-0017 §5** now reads: "decode each image once with Pillow, apply EXIF
  orientation" — one decode per **analysis**, not one decode per image. A payload
  whose tag the strip removed is decoded once for the orientation and once by the
  engine's `decode_frame`, so `decode_frame`'s transpose becomes a no-op on the
  handed bytes.

## Consequences

- A phone JPEG is detected, cropped and embedded in its displayed geometry, and
  the vector no longer depends on how the file stored its pixels. Measured with
  the F5 pins: vector difference 8.1e-6 (`Orientation = 6`) and 1.6e-5
  (`Orientation = 3`) against the 5e-3 tolerance, while the sideways layout
  differs by 1.94e-2.
- **The cost is a second decode and a lossy re-encode for every tagged image**, at
  `_ORIENTED_QUALITY` (JPEG quality 95). An image that carries no orientation tag,
  a payload the strip leaves tag-free (a plain JPEG, PNG or WebP), and a container
  whose tag survives the strip (TIFF, AVIF) pay nothing.
- `DecodedImage.width` and `height` stay the header dimensions the pixel cap was
  measured on; they are not swapped for a rotated working copy. The cap is a
  security bound on the declared header, not a description of the bytes.
- A container Pillow cannot re-encode keeps its tag-free, sideways pixels; the
  code says so with a `shortcut:` comment. No allow-listed container does that
  today, and it is a recorded residual, not a silent pass.
- An `Orientation` entry whose declared type is not an integer (Pillow returns
  `bytes` for a BYTE- or UNDEFINED-typed one) names no rotation, so it is treated
  as upright: the pixels are left alone and the payload still decodes, which keeps
  the refusal taxonomy (conventions §8.1) to the decoder seam.
- The stored original, its digest and the storage key are untouched, because the
  re-encode is confined to the in-memory working copy.
- **Reversal:** supersede this record; do not edit it or reinstate the tag in the
  working copy.

## Alternatives

### Forward the orientation tag inside the working copy

- **What it was:** leave `Orientation` in the stripped bytes and let
  `decode_frame` transpose, which is the ADR-0017 §5 path with no second decode.
- **Rejected because:** it puts metadata back into the working copy, against
  ADR-0018 D3 and conventions §9. The F5 pins fail it on `assert 3 == 1`, and the
  strip would have to grow a keep-list of "safe" metadata.

### Hand the engine a decoded frame instead of bytes

- **What it was:** change `FaceStageEngine.detect` / `embed_batch` to take an
  `RGB` frame, orient it once in the media layer and never re-encode.
- **Rejected because:** it breaks the pinned seam the engine doubles and the
  onnx adapter implement (`pipeline/faces.py:61`, ADR-0018 D6), and a test may not
  be edited to fit an implementation. The re-encode is the cheaper price.

### Rotate inside `strip_exif`

- **What it was:** let `strip_exif` decode, transpose and re-encode when it finds
  an orientation tag.
- **Rejected because:** it makes the strip's byte-level guarantee conditional on
  an encoder's defaults, which is exactly what ADR-0020 D2 and ADR-0018
  §Alternatives forbid. The rotation is a separate step so the strip keeps one
  shape.

### Hard-code the rotation for the pinned values

- **What it was:** a `{3: ROTATE_180, 6: ROTATE_270}` map, measured to pass the
  F5 pins.
- **Rejected because:** it is a map of the test's fixtures, not the rule.
  `Orientation = 8` still returns the sideways box `(4, 4, 8, 8)` instead of
  `(20, 4, 8, 8)`, and 2, 4, 5 and 7 are silently wrong. `ImageOps.exif_transpose`
  is the general shape and is one call.
