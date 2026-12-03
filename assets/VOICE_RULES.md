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
- ALWAYS use the second character: Mecmation with the BLACK shirt
  (`"shirt": [34, 34, 34]` in gestures.json; reference raw image:
  projects/mecmation_landrover/raw/character_black_ref.png). Do not use the red shirt.
