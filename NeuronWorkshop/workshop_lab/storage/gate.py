"""Freeze baseline evidence and test later checkpoints for missing measurements, concentration and regressions."""
from __future__ import annotations
from collections import Counter
from workshop_lab.storage.history import canonical
from workshop_lab.storage.history import error_cost
from workshop_lab.storage.history import grade
from workshop_lab.storage.history import sha
from workshop_lab.storage.history import token

def fingerprint(h, suite, node):
    return sha(canonical(h._read('runs/' + token(suite), node)))

def evaluate(h, policy, node):
    base = policy['base']
    if policy.get('schema') != 1 or base == node or (not policy['suites']):
        raise ValueError('Wrong policy or candidate')
    if base not in h.ancestors(node):
        raise ValueError('Candidate does not descend from baseline')
    if hasattr(h,'verify'):h.verify(node)
    else:h.model(node)
    outcomes = {}
    messages = []
    wins = set()
    harm = set()
    labels = Counter()
    unknown = []

    def group(c, suite, k):
        return c.get('group') or c.get('stimulus') or suite + '/' + k
    for suite, expected in policy['suites'].items():
        old = h.answers(suite, base, True)
        if len(old) != expected['n'] or fingerprint(h, suite, base) != expected['run']:
            raise ValueError('Baseline changed ' + suite)
        if node not in h.names('runs/' + token(suite)):
            unknown.append(suite)
            continue
        cases = h.cases(suite)
        new = h.answers(suite, node, True)
        improve = []
        worse = []
        equal = []
        flips = 0
        for k, c in cases.items():
            delta = error_cost(c, old[k]) - error_cost(c, new[k])
            g = group(c, suite, k)
            if delta > 0:
                improve.append(k)
                wins.add(g)
                label = c.get('language') or c.get('lang')
                if not label and c.get('exact') and (len(c.get('accept', [])) == 1) and (len(c['accept'][0]) <= 8):
                    label = c['accept'][0]
                if label:
                    labels[label] += 1
            elif delta < 0:
                worse.append(k)
                harm.add(g)
            elif old[k] != new[k] and grade(c, old[k]) and grade(c, new[k]):
                equal.append(k)
            if old[k] != new[k]:
                flips += 1
        if len(worse) > policy['loss_limit']:
            messages.append(suite + ' exceeds the per-suite loss limit')
        outcomes[suite] = dict(total=len(old), changed=flips, improved=improve, regressed=worse, valid_rewrites=equal, run=fingerprint(h, suite, node))
    if unknown:
        messages.append('Untested suites')
    if len(wins - harm) < policy['minimum_groups']:
        messages.append('Insufficient distinct groups improved without any loss')
    if len(labels) < policy['minimum_labels']:
        messages.append('Gains concentrated in too few labels')
    return dict(policy_sha=sha(canonical(policy)), node=node, model=h.node(node)['weight_sha'], suites=outcomes, untested=unknown, labels=dict(labels), groups_improved_without_loss=len(wins - harm), groups_harmed=len(harm), groups_mixed=len(wins & harm), issues=messages, decision='incomplete' if unknown else 'hold' if messages else 'meets_configured_checks')

__all__ = ['fingerprint', 'evaluate']
