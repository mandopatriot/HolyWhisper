"""Settings for sung lines in the subtitle writers and the default layout.

Kept out of config.py, which is at its module-length limit. The rule's own thresholds are
``sung_rule.Thresholds``; nothing reads them from the environment yet.
"""

import os

#: Write a segment flagged ``sung`` between music notes in SRT, VTT, TXT and TSV output
#: ("\u266a La la la \u266a"), as subtitles mark lyrics. JSON keeps the plain text and the flag
#: either way. On eight titles, 84% of the marks the rule would write were on lines a human
#: subtitle also marks as sung (a children's show whose characters talk in rhythm over music
#: was the weakest, 71%); off writes sung lines like any other.
SUNG_LINES_MARKS = os.environ.get("SUNG_LINES_MARKS", "true").strip().lower() in ("true", "1", "yes")
