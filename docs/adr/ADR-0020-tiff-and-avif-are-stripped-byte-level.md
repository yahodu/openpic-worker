# ADR-0020 — TIFF and AVIF join the supported set, stripped byte-level, and only HEIC/HEIF stay refused

| Field | Value |
| ----- | ----- |
| Status | Accepted |
| Date | 2026-12-04 |
| Ticket | OP-169 |
| Deciders | openpic-worker-testcase-writer (RED pins t_d78e504c), decision card t_bfb598e5 |
| Supersedes | — (an addition: ADR-0016 D6 and ADR-0018 D3/D4 stay true as written) |

## Context

`docs/API Contract.md` §5.1.1 advertises seven original containers
(`docs/API Contract.md:1282`): `image/jpeg`, `image/png`, `image/webp`,
`image/avif`, `image/heic`, `image/heif` and `image/tiff`. OP-169 F1
(`49bde82`, PR #238) shipped a `decode_image` that refused four of those seven as
`unsupported_format`, because the strip could then cover JPEG and PNG only; the
WebP lane (PR #242, `cfc6a55`) closed one of the four, leaving TIFF, AVIF, HEIC and
HEIF.

Two of those four are advertised to a camera-owning uploader:

1. **A TIFF refusal kills camera RAW.** The webapp accepts a RAW original as
   `image/tiff` (`openpic-webapp apps/web/src/server/settings/upload-guards.ts:85-93`),
   and the pipeline reads the original object, not a webapp derivative, so a
   worker-side TIFF refusal turns an accepted upload into a failed job.
2. **Pillow 13 decodes both formats.** The pinned decoder opens `.tiff` and
   `.avif`; it opens neither `.heic` nor `.heif` (ADR-0016 §Context, measured
   2026-12-04). So the decoder is not the constraint that keeps TIFF and AVIF
   refused — the strip was.

`docs/CONVENTIONS.md` §9 states the strip rule with no container qualifier: EXIF is
stripped before any derivative is written. ADR-0018 §Alternatives rejects a
`Pillow.save()` re-encode, so the strip has to be a byte rewrite that keeps the
decoded pixels and the digest. ADR-0018's Consequences promised the containers the
stripper could not sanitise "their own card"; its 2026-12-04 amendment records the
transient TIFF/AVIF refusal and names this record's reservation. Decision card
`t_bfb598e5` chose option (c): byte-level strips for WebP, TIFF and AVIF, with the
refusal kept for HEIC/HEIF alone.

## Decision

**D1 — the supported set is JPEG, PNG, WebP, TIFF and AVIF.** Every one of the
five is decoded and stripped byte-level before the engine or a derivative sees it;
no `Pillow.save()` and no re-encode runs (ADR-0018 §Alternatives).

**D2 — each strip removes metadata bytes and relocates the pixels, never parses
them.** A TIFF's IFD0 is rebuilt without the metadata tags — `Make`, `Model`,
`ImageDescription`, `Software`, `DateTime`, `Artist`, `Copyright`, GPS (`0x8825`),
Exif (`0x8769`), MakerNote (`0x927C`), XMP (`0x02BC`), IPTC (`0x83BB`), Photoshop
(`0x8649`), Interoperability (`0xA005`) and the GeoTIFF pair (`0x830E`, `0x8482`) —
and the strip, tile or JPEG-interchange payload is copied to its new offset so
every offset stays valid. Dropping a pointer drops the sub-IFD it named, so the GPS
block, the Exif block and its MakerNote are removed whole and never inspected. An
AVIF loses the `Exif` and `XMP ` items from `meta`: the `infe` entry, the `iloc`
extent, the `iref` reference and the `mdat` payload bytes go, and every surviving
extent is shifted for both shrinks. The coded image item is never touched.

**D3 — HEIC/HEIF are refused as `unsupported_format`, with the recorded reason.**
ADR-0016 D6 stays true as written: Pillow has no HEIF plugin, so such an upload is
an upload-guard gap, not corrupt bytes, and `_UNSTRIPPABLE_FORMATS` is exactly
`{MediaFormat.heic, MediaFormat.heif}`.

**D4 — the byte-level shape is the only permitted strip shape.** Any future
container support extends `strip_exif` with a removal and a relocation. A re-encode
is not an acceptable shortcut, because it needs a full decode before the strip and
destroys the original digest the report and the storage key are built on.

Measured on the pinned Pillow 13.0.0 with the OP-169 fixtures
(`tests/unit/test_media_tiff_avif_strip.py`, 2026-12-04): the crafted TIFF shrinks
362 B → 126 B and the crafted AVIF 535 B → 314 B, both with byte-identical decoded
pixels; a clean TIFF and a clean AVIF decode unchanged.

**D2 addendum — the WebP chunk set (2026-12-04).** D2 above lists the TIFF tag ids
and the AVIF `Exif`/`XMP ` items; the WebP arm shipped ahead of this record (PR
#242, `cfc6a55`) and its chunk set is recorded here, in the same shape. A WebP
loses its `EXIF` chunk and its `XMP ` chunk, and a surviving `VP8X` chunk clears
its two metadata announcement bits — `0x08` for EXIF and `0x04` for XMP — because
a `VP8X` must not announce a chunk that is gone. The `VP8X` chunk itself and every
other flag bit survive, so the canvas size and the feature flags stay as the
encoder wrote them; dropping the chunk or zeroing the whole flags byte would
misstate both. The strip is a RIFF chunk rewrite with no re-encode, per D4: the
`VP8 `/`VP8L` bitstream is copied byte for byte, the `ALPH` chunk is untouched, an
odd-length chunk's pad byte is stepped over rather than counted, and the RIFF size
field is repacked to the shorter body. Measured on the pinned Pillow 13.0.0: the
RGBA fixture — 538 B, `VP8X` flags `0x1c`, chunks `VP8X`, `ALPH`, `VP8 `, `EXIF`,
`XMP ` — becomes 102 B with flags exactly `0x10`, alpha kept and both metadata bits
clear, and the 1x1 RGB fixture — 520 B, flags `0x0c` — becomes 84 B with flags
`0x00`; both decode to the same pixels and the strip is idempotent. The pins are
`tests/unit/test_media_webp_strip.py` (`TestTheWebpStripCoversXmp`, PR #249, which
also pins the odd-length pad) and the follow-up `t_35986eed`, which pins the
`VP8X` chunk and that `0x10` flags byte against a strip that drops or zeroes them.
ADR-0018 D3 names the JPEG `APP1` segment and the PNG chunks only, so this
addendum is what makes the recorded chunk set cover all five supported containers.
It records the landed fact and decides nothing new: D1–D4 above stand unchanged.

## Consequences

- RAW uploads accepted as `image/tiff` and AVIF uploads work again; the advertised
  allow-list and the worker's answer agree for five of the seven containers.
- The WebP strip landed ahead of this record in its own PR (#242, `cfc6a55`); this
  record and the TIFF/AVIF strips land together.
- HEIC/HEIF remain an advertised/refused mismatch. That debt stays ADR-0016's,
  recorded there and here, and is not silently narrowed: `sniff_magic` still
  recognises all seven containers and `decode_image` is what refuses the pair.
- The strips drop metadata tags whole and never parse a MakerNote or an XMP packet,
  so a nested payload inside one is gone rather than sanitised.
- The decoded pixels are unchanged while the working copy is shorter, so a
  derivative and a digest built from the working copy still describe the same
  image.
- **Recorded residual.** A TIFF whose pixel data is not located by a strip, tile or
  JPEG-interchange tag, and a multi-page TIFF's second IFD (the rebuild keeps IFD0
  and clears the next-IFD pointer), and an AVIF whose indexed item data lives
  outside `mdat` (for example in `idat`), are returned unchanged rather than risk a
  corrupt rewrite. Those are unreachable for the measured fixtures and are the next
  widening, not a silent pass.
- The refusal-order classification fix — whether an allow-listed but unstrippable
  container should be classified before or after `enforce_limits` — is routed to
  `t_497ba44c` → `t_33c06602` and is not re-decided here.
- **Reversal:** supersede this record; do not edit it. Reverting to the PR #238
  posture would break RAW and AVIF uploads the contract and the webapp accept.

## Alternatives

### Provision `pillow-heif` now

- **What it was:** add the HEIF plugin so HEIC/HEIF decode and strip too, closing
  all seven containers in one change.
- **Deferred, not rejected because:** it puts a vendor binary wheel on every host
  and in the merge gate, against ADR-0016's decoder constraint; ADR-0016 D6 already
  records HEIC/HEIF as a follow-up record. This record does not widen the decoder.

### Narrow the advertised allow-list to the four stripped containers

- **What it was:** make the contract and the webapp accept only JPEG, PNG, WebP
  (and later TIFF/AVIF), so no refusal is needed for HEIC/HEIF.
- **Rejected because:** it deletes the RAW and HEIC uploads the webapp accepts
  today, and the contract row is the advertised surface the uploader builds
  against.

### Keep refusing TIFF and AVIF

- **What it was:** the shipped PR #238 posture — decode only the containers a
  strip already covered, and refuse the rest.
- **Rejected because:** the decoder handles both formats, the contract advertises
  both, and a TIFF refusal fails a RAW upload the webapp accepted. The strip rule
  in conventions §9 carries no container qualifier, so the gap was the strip, not
  the format.

### Re-encode the pixels to drop the metadata

- **What it was:** decode to pixels and encode a fresh TIFF or AVIF, so no
  metadata can survive.
- **Rejected because:** ADR-0018 §Alternatives already rejects it — it needs a full
  decode before the strip, destroys the original digest, and makes the guarantee
  depend on an encoder's defaults.
