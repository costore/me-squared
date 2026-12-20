"""Check the remaining pilot finalists with the identical two-eye thresholds."""
from . import plica_light as p
from .common import ROOT,read,write,digest

PAGE=p.PAGE/'reserve'


def reserve(pilot,repeat):
    known=set(repeat['comparisons'])
    if not known.issubset(pilot['accepted']):
        raise ValueError('Unregistered repeat case')
    return [] if repeat['accepted'] else [k for k in pilot['accepted'] if k not in known]


def retake():
    first=p.PAGE
    entry=read(first/'decision.json')
    last=first/'held.json'
    if entry['pilot']!=digest(first/'pilot.json') or entry['held']!=digest(last):
        raise ValueError('Review requires both records')
    pilot=read(first/'pilot.json')
    labels=reserve(pilot,read(last))
    if not labels:
        return entry
    try:
        p.PAGE=PAGE
        final=p.pass_through('held',labels)
    finally:
        p.PAGE=first
    if (final['setup']!=pilot['setup'] or final['contact']!=pilot['contact'] or
          any(pilot['views'][key]['R']['asset']!=final['views'][key][k]['asset']
              for key in final['views'] for k in 'LR')):
        raise ValueError('Different study conditions')
    record=dict(source=digest(first/'decision.json'),held=digest(PAGE/'held.json'),
        winner=next(iter(final['accepted']),None))
    write(PAGE/'decision.json',record)
    print('Reserve eye choice',record['winner'],flush=True)
    return record


if __name__=='__main__':
    retake()
