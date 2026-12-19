"""One independent proposal, preservation of rejected experiments and explicit local selection."""
from .common import read,write
from .feedback import WORK
from .polish import trial


def search(module,initial,dest,name,views,reason='',errors=(),require_local=True):
    source=WORK/read(WORK/(initial+'.json'))['best']
    output=WORK/(dest+'.json')
    if output.exists() and read(output)['initial']==source.name:
        return read(output)
    best=source
    skipped=[]
    if reason:
        skipped.append(reason)
    else:
        try:
            result=trial(source,name,module.proposal,module.criterion,views=views.split())
            operations=read(WORK/name/'changes.json')
            if operations['local_improved'] or not require_local:
                best=result
            elif result!=source:
                operations.update(accepted=False,override_reason='No independent improvement on the targeted measurement')
                write(WORK/name/'changes.json',operations)
        except errors as err:
            rejected=WORK/'rejected'/name
            rejected.mkdir(exist_ok=True,parents=True)
            key=0
            while (rejected/str(key)).exists():
                key+=1
            (WORK/name).rename(rejected/str(key))
            skipped.append(str(err))
    summary=dict(initial=source.name,best=best.name,skipped=skipped,local_gate=require_local)
    write(output,summary)
    return summary
