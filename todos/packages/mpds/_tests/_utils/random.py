# SPDX-License-Identifier: Apache-2.0

import random


def random_utf8_string(
    length: int = 1,
    *,
    rng: random.Random | None = None,
) -> str:
    rng = rng or random.Random()

    result = []

    while len(result) < length:
        codepoint = rng.randint(0, 0x10FFFF)

        if 0xD800 <= codepoint <= 0xDFFF:
            continue

        result.append(chr(codepoint))

    return "".join(result)