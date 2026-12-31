"""Probe whether an edit respects a requested class code versus the class name."""
from __future__ import annotations
from .behavior import routed

__all__=["stress"]


def stress(examples,labels,codes,*,positive=("Return only the class code. ",),
           negative=("Give the name of the class in words. ",)):
    """Return matched instruction pairs for any number of labelled classes.

    Each row in examples has one text per class in the same order as labels
    and codes. Keep the material disjoint from activation fitting.
    """
    rows=[list(row) for row in examples]
    names=list(labels)
    abbreviations=list(codes)
    positive,negative=list(positive),list(negative)
    if not rows or len(names)<2 or not positive or not negative or set(positive)&set(negative):
        raise ValueError("Choose examples and separate positive and negative instructions")
    if not all(type(v) is str and v.strip() for v in [*names,*abbreviations,*positive,*negative]):
        raise ValueError("Provide nonempty class names, codes and instructions")
    results=dict(transfer=routed(rows,positive,codes=abbreviations),
                 similar_transfer=routed(rows,negative,codes=names))
    prompts=[prompt for pairs in results.values() for prompt,_ in pairs]
    if len(set(prompts))!=len(prompts):
        raise ValueError("One or more prompts are repeated")
    return results
