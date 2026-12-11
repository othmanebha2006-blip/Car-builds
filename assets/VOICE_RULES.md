# Voiceover rules (from the user, default for all future videos)

**Default now: do not touch the voice at all** (no cuts, no pause removal, no processing). Only cut pauses if the user explicitly asks in that message.

"Cut the spaces" (only when asked) means: remove **only the clear pauses** where the speaker stops. Never touch the parts he reads smoothly.

- Tool: `tools/cut_pauses.py IN.wav OUT.wav` (defaults: -47 dB, pauses >= 0.15 s, shortened to 0.10 s).
- A pause = true silence for at least 0.15 s. Shorter gaps between words are the natural flow: left as they are.
- Each pause keeps 50 ms after the last word and 50 ms before the next, joined with an 8 ms crossfade inside the silence,
  so no word start or end is clipped (no "swallowed" words).
- Do not change the voice: no de-esser, no click repair, no filtering, no loudness change (`"keep_voice": true`).
- The old aggressive `tighten.py` (-40 dB, gaps > 90 ms -> 60 ms) and `clean_vo.py` are not used any more unless asked.

## Character (character-only videos)
The user runs TWO pages. Use whichever character the user gives for each video
(if none is named, ask which page before rendering; default to Mecmation black).
- Page 1 - Mecmation, BLACK shirt: gestures.json `"shirt": [34, 34, 34]`
  (reference: projects/mecmation_landrover/raw/character_black_ref.png).
- Page 2 - Tecmation, NAVY shirt, beanie text "@Tecmation", WHEEL/RIM chest logo (not the steering wheel):
  `"character": "assets/characters/tecmation_character.png", "shirt": [46, 68, 109]`
  (reference: assets/characters/tecmation_reference.png). Project folders: projects/tecmation_*.

## Video / mouth (character-only videos)
- Render at 30 fps with the classic mouth, EXACTLY like the early videos (those got views).
  The user rejected the 60 fps versions (BMW M, BMW 3 Series): no 60 fps, no mouth smoothing.
- Slow-paced voices (ElevenLabs): when the user asks to cut pauses and the voice still sounds slow, use the
  firmer setting `cut_pauses.py IN OUT -40 0.08 0.06` (gaps under -40 dB >= 80 ms -> 60 ms). The user said
  the default (-47 / 150 ms) "didn't cut" on the Nissan voice.
