# Celeb-DF test splits (test-only; never trained or tuned on)

## Celeb-DF v2 (downloaded 2026-12-02, 9.95 GB zip, 6,533 entries; raw data in ~/data/celebdf_raw/v2, not in git)

Official test list `List_of_testing_videos.txt`: **518 videos** = 178 real (108 Celeb-real + 70 YouTube-real) + 340 fake (Celeb-synthesis).
Label column: 1 = real, 0 = fake. Full release: Celeb-real 590, YouTube-real 300, Celeb-synthesis 5,639 videos.

Caveat for the paper: official Celeb-DF v2/++ test splits share identities with their train splits (Harraq & Aldwairi, arXiv 2611.13992);
irrelevant for us (no Celeb-DF training), see docs/DECISIONS.md 2026-12-02.

## Celeb-DF++

Not downloaded yet: the OneDrive share needs a signed-in browser (anonymous API access returns HTTP 401).
