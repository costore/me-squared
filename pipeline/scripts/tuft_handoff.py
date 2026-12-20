"""Bind a saved optical experiment to the source .blend and edited physical materials."""


def matches(record,spec,source,decision):
    chosen=record['control']
    return (record['source']==source and spec['decision']==decision
            and spec['groom']==chosen['groom'] and spec['channels']==chosen['channels'])
