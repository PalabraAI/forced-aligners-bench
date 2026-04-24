# Standalone UnitY2 forced alignment extractor from [seamless](https://github.com/facebookresearch/seamless_communication) project

Standlone UnitY2 forced alignment extractor from [seamless](https://github.com/facebookresearch/seamless_communication) project that has internal version of lite [fairseq2 (v 0.2.*)](https://github.com/facebookresearch/fairseq2/tree/v0.2.0), that doesn't require C++ compilation of `fairseq2n` (native part of fairseq2).

For example usage please refer to [notebook](examples/align_example.ipynb).

## Supported languages

UnitY2 forced alignment supports **38 languages** (ISO-639-3 codes):

```
arb, ben, cat, ces, cmn, cym, dan, deu, eng, est, fin, fra, hin, ind,
ita, jpn, kan, kor, mlt, nld, pes, pol, por, ron, rus, slk, spa, swe,
swh, tam, tel, tgl, tha, tur, ukr, urd, uzn, vie
```

Source of truth (update here if the card changes):
[`seamless_unity_aligner/deps/seamless_communication/cards/nar_t2u_aligner.yaml`](seamless_unity_aligner/deps/seamless_communication/cards/nar_t2u_aligner.yaml) — `unit_langs:` field (lines 13–52).

### Maintainer 
Ivan Iakovlev
