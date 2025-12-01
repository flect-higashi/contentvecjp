"""
Label Encoder.

Adapted from Fairseq https://github.com/facebookresearch/fairseq,
licenced under the MIT licence found in the
https://github.com/facebookresearch/fairseq/blob/main/LICENSE
Copyright (c) Facebook, Inc. and its affiliates.
"""
from typing import List


class LabelEncoder(object):
    def __init__(self, dictionary) -> None:
        self.dictionary = dictionary

    def __call__(self, label: str) -> List[str]:
        return self.dictionary.encode_line(
            label, append_eos=False, add_if_not_exist=False,
        )
