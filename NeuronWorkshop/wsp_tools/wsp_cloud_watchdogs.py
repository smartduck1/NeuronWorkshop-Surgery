"""Portable foreground supervision of grouped weight searches.

No cloud account, shell, network calls or process management are involved.
This is an advisory gate between trials. Check provider billing independently,
including storage, startup and idle charges. Stopping a search does not stop
a rental.
"""
from __future__ import annotations
from collections import deque
import time

from workshop_core.common import (as_int,canonical,digest,json_new,keys,loads,name_ok,
                                  number,publish_dir,require)


def check_vram(device=0):
    """Query a visible CUDA device if available. Leave other processes alone."""
    as_int(device,"device")
    try:import torch
    except ImportError:return {"available":False}
    if not torch.cuda.is_available() or device>=torch.cuda.device_count():return {"available":False}
    free,total=torch.cuda.mem_get_info(device)
    return dict(available=True,device=device,free_mib=free/2**20,total_mib=total/2**20)


def ensure_clean_gpu(min_free_mib,*,device=0,probe=None):
    """Require observed free memory. Never evict another worker."""
    require(number(min_free_mib)>=0,"Specify nonnegative required memory")
    result=(probe or check_vram)(device)
    require(result.get("available")is True and number(result.get("free_mib"))>=min_free_mib,
            "Requested GPU memory is unavailable")
    return result


class SpeedGuard:
    """Require consecutive low-throughput observations before reporting a slowdown."""
    def __init__(self,min_tps,max_vram_mib=None,max_consecutive_slow=2):
        require(number(min_tps)>0,"Specify a positive throughput threshold")
        require(max_vram_mib is None or number(max_vram_mib)>0,"Specify a positive memory limit")
        self.minimum=min_tps
        self.maximum=max_vram_mib
        self.limit=as_int(max_consecutive_slow,"patience",1)
        self.slow=0

    def record(self,probe_id,tps,chunks,*,used_mib=None):
        name_ok(probe_id)
        require(number(tps)>=0,"Throughput must be nonnegative")
        as_int(chunks,"chunks")
        if self.maximum is not None:require(number(used_mib)>=0,"Supply the observed memory usage")
        self.slow=self.slow+1 if chunks==0 or tps<self.minimum else 0
        too_large=self.maximum is not None and used_mib>self.maximum
        return dict(probe=probe_id,slow=self.slow,tps=tps,chunks=chunks,
                    alarm=too_large or self.slow>=self.limit,memory_exceeded=too_large)


class WatchdogHub:
    """Pause a foreground Campaign between trials with a bounded chain of observations.

    A caller supplies an optional probe returning reachable, free_mib, loss,
    grad_norm, alive and/or spent_usd fields. Configure a conservative trial
    reserve for an advisory time or cost budget.
    """
    def __init__(self,*,seconds=None,rate_per_hour=0.,max_usd=None,spent_usd=0.,
                 reserve_seconds=0.,min_free_mib=None,max_grad_norm=None,max_loss=None,
                 require_network=False,probe=None,clock=time.monotonic,tail=64):
        for v in (seconds,max_usd,max_grad_norm,max_loss):
            require(v is None or number(v)>0,"Use positive limits")
        for v in (rate_per_hour,spent_usd,reserve_seconds):
            require(number(v)>=0,"Use nonnegative estimates")
        require(min_free_mib is None or number(min_free_mib)>=0,"Set a nonnegative memory threshold")
        require(max_usd is None or rate_per_hour>0,"Set the hourly rate to estimate a cost threshold")
        require(type(require_network)is bool and (probe is None or callable(probe)),"Invalid telemetry source")
        self.probe=probe
        self.clock=clock
        self.start=self.last=number(clock())
        self.rate=rate_per_hour
        self.initial=self.spent=spent_usd
        self.reserve=reserve_seconds
        self.limits=dict(seconds=seconds,max_usd=max_usd,min_free_mib=min_free_mib,max_grad_norm=max_grad_norm,
                         max_loss=max_loss,require_network=require_network)
        self.total=0
        self.head=digest([self.limits,self.rate,self.initial,self.reserve])
        self.window=deque(maxlen=as_int(tail,"record count",1,4096))
        self.trip=[]

    def _time(self):
        now=number(self.clock())
        require(now>=self.last,"Clock moved backwards")
        self.last=now
        return now-self.start

    def _cost(self,elapsed):
        return number(max(self.spent,self.initial+elapsed*self.rate/3600))

    def est_true_cost(self):
        """Estimate using the larger of observed spend and elapsed cost."""
        return self._cost(self._time())

    def tick(self,values=None,*,trial=None):
        """Record one observation. Once tripped, a hub stays paused."""
        if values is None:values={}if self.probe is None else self.probe()
        keys(values,[],["reachable","free_mib","loss","grad_norm","alive","spent_usd"])
        elapsed=self._time()
        faults=[]
        observed={}
        for k in ("alive","reachable"):
            if k in values:
                require(type(values[k])is bool,"Expected a boolean health value")
                observed[k]=values[k]
            if k=="alive"or self.limits["require_network"]:
                if not observed.get(k,k=="alive"):faults.append(k)
        for k,threshold,sign in [("free_mib","min_free_mib",-1),("grad_norm","max_grad_norm",1),("loss","max_loss",1)]:
            limit=self.limits[threshold]
            if k in values:
                try:
                    v=number(values[k])
                    require(k=="loss"or v>=0,"Negative measurement")
                except (ValueError,OverflowError):
                    observed[k]=None
                    faults.append("invalid "+k)
                    continue
                observed[k]=v
                if limit is not None and sign*v>sign*limit:faults.append(k)
            elif limit is not None:faults.append("missing "+k)
        if "spent_usd"in values:
            v=number(values["spent_usd"])
            require(v>=self.spent,"Spend must be cumulative")
            self.spent=v
            observed["spent_usd"]=v
        cost=self._cost(elapsed)
        due=elapsed+self.reserve
        projected=number(cost+self.reserve*self.rate/3600)
        if self.limits["seconds"]is not None and due>=self.limits["seconds"]:faults.append("time budget")
        if self.limits["max_usd"]is not None and projected>=self.limits["max_usd"]:faults.append("cost estimate")
        if not self.trip:self.trip=list(faults)
        self.total+=1
        row=dict(sequence=self.total,parent=self.head,elapsed=elapsed,estimate=cost,forecast=projected,
                 observed=observed,faults=faults,paused=bool(self.trip))
        if trial is not None:row["trial"]=digest(trial)
        self.head=digest(row)
        row["id"]=self.head
        self.window.append(row)
        return loads(canonical(row))

    def feed_line(self,line):
        """Accept one bounded JSON object of telemetry from an explicit trusted source."""
        require(type(line)in(str,bytes)and len(line)<=8192,"Expected one telemetry record")
        return self.tick(loads(line))

    def compact_key_line(self):
        status="paused"+" ("+", ".join(self.trip)+")" if self.trip else("ready"if self.window else"unobserved")
        return f"{self.total} observations · {status} · USD {self.est_true_cost():.4f} estimated"

    def snapshot(self):
        return loads(canonical(dict(type="workshop.telemetry.v1",limits=self.limits,initial=self.initial,
                    reserve_seconds=self.reserve,rate=self.rate,head=self.head,total=self.total,
                    trip=self.trip,tail=list(self.window))))

    def flush_all(self,folder):
        result=self.snapshot()
        with publish_dir(folder)as dest:json_new(dest/"telemetry.json",result)
        return result

    def run(self,campaign,steps=1,*,on_trial=None,temp_dir=None):
        """Advance while healthy. Each committed trial survives a subsequent pause."""
        def observe(trial):
            self.tick(trial=trial)
            if on_trial is not None:on_trial(trial)
        def stop():
            return bool(self.trip)or self.tick()["paused"]
        status=campaign.run(steps=steps,on_trial=observe,stop=stop,temp_dir=temp_dir)
        if self.trip:status["reason"]="telemetry pause"
        return dict(search=status,supervision=self.snapshot())
