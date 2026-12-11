"""Settings for the decoder-loop guards in post-processing (``post_processing``).

Kept out of config.py, which is at its module-length limit.
"""

from modules.core import config_paths

#: Drop a segment whose text compresses more than this (len / zlib-compressed len, Whisper's
#: compression ratio). A decoder loop ("a, a, a, ..." 220 times) compresses 26-44 times; no
#: real line in the A380 test set went above 2.83 ("BING BING BING ..." in a human caption),
#: and Whisper's own 2.4 would drop real chants such as "McQueen! McQueen! ..." (2.65). 0
#: turns the check off.
HALLUCINATION_COMPRESSION_RATIO = config_paths.float_env("HALLUCINATION_COMPRESSION_RATIO", 4.0, minimum=0.0, maximum=100.0)
