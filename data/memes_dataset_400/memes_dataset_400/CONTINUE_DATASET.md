# How to continue the meme dataset (for a new Claude chat)

Paste this into a new chat: "Read CONTINUE_DATASET.md in my memes_dataset_400 folder and do the next mixed batch."

## State (after meme_3000 — TARGET OF 3,000 REACHED; user asked to stop here (5 Dec 2026))
- File: `annotations_dataset.xlsx` – 3000 rows, 1500 offensive / 1500 non-offensive.
- Images: `meme_401.jpg` … `meme_3000.jpg` in this folder (earlier ones use older names).
- Columns: Meme_ID, Image_Filename, Meme_Text_Original, Language (Malayalam/English/Manglish), English Translation, Sarcasm, Humour, Irony, Emotion (Happy/Sad/Angry/Fear/Surprise/Neutral), Offensive (Yes/No), Explanation.
- Mixed English + Malayalam text = Manglish.
- Spreadsheet artifact (one tab per batch): https://claude.ai/artifact/8yM88cF9Qy8UVV6wg1DY4p

## Balance rule
- Batch size: 100 memes per batch (from meme_787 onwards; set by the user on 3 Dec 2026).
- Each mixed batch of 100: 50 offensive / 50 non-offensive (the overall split reached 893/893 after meme_1786). (Batch 2795–3000 went 101/105 to finish exactly at 1,500/1,500. Batch 2745–2794 went 25/25, 50 memes, first DMM batch; non-offensive picks favour Manglish at the user's request. Batch 2687–2744 went 29/29, only 58 memes, because the grid stopped loading. Batch 2587–2686 went 50/50. Batch 2487–2586 went 50/50. Batch 2387–2486 went 50/50. Batch 2287–2386 went 50/50. Batch 2187–2286 went 50/50. Batch 2087–2186 went 51/49. Batch 1287–1386 went 58/42 because only 42 usable non-offensive memes were found.)
- Review ~140 candidate posts to end up with 100 usable ones. Device file tools take at most 50 files per call, so commit images in two calls.
- Alternate offensive and non-offensive rows inside a batch.

## Sources
- Used up: @ffc_trolls, @kukucha.official (all 321 posts).
- Used up: @fan.fight.club.unlimited — the web grid ends at post CG0PAzHHKLO (index 3061; checked twice on 5 Dec 2026, nothing loads past it).
- Current: @dankmemesmalayalam (DMM, ~2,587 posts, mostly English/Manglish; many reels, politics and religion jokes, few offensive memes). Photo posts (newest first, as of 5 Dec 2026) reviewed down to grid index ~1,096 (post BhROeGxjl9t area). If more are ever needed, continue from photo post ~1,097. Only ~10% of DMM photo posts are usable offensive memes, so expect to review ~500 photo posts per 50 offensive. Grid loading tip: scrollIntoView() on the last post link keeps the grid loading when the pane is hidden.
- Clean/no-use: troll.love.malayalam (news), mallutrolls.in and thallu_trolls (reels only), film_fight_club_official (reels only).
- Skip: Tamil memes, posts targeting private individuals, screenshots of real people's personal reels/comments, plain photos of real people with no meme, memes built on song lyrics, darkened-face (skin-colour) edits, Dileep-case/rape references, minors.

## Method
1. Built-in browser on instagram.com (user is signed in). Collect post links + image URLs from the profile grid (scroll ~25 times to load ~250 posts).
2. In the page, fetch each image, re-encode to JPEG (max width 1080) on a canvas, and save ALL of them as JSON bundles (id → base64), split into two ~20 MB parts, via `<a download>` (the user may need to allow multiple downloads in the built-in browser) into Downloads; request access to Downloads, stage the bundle, decode.
3. Check for duplicates against existing images (perceptual hash).
4. Read each meme, transcribe, translate, label all columns; add "Source: https://www.instagram.com/p/<id>/" in the spreadsheet review note.
5. Before saving, re-read the Excel on disk to confirm no user edits; append rows; commit images + Excel; add a spreadsheet tab.

## Planned public data
- MDMD (Misogyny Detection Meme Dataset, Ponnusamy et al., LREC-COLING 2024), Malayalam part ~1,000 memes, CC BY-NC 4.0. User to request it from the organisers and place it in a folder; then re-annotate into these columns with source credit.
