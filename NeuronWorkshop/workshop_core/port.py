"""Thread-safe local live inputs, portable telemetry, bounded recall and explicit numerical actions.

No files or commands are opened based on model output. Supply a callable
sink(frame) or process.exchange to connect a runtime to accepted events.
Messages are distinct from physical checkpoint edits.
"""
from __future__ import annotations

import math
from pathlib import Path
import re
import sqlite3
import threading

from .common import as_int,canonical,digest,is_link,loads,name_ok,number,require,WorkshopError


def _clean(x):
    return loads(canonical(x))


def _text(s):
    require(type(s)is str and 0<len(s.strip()) and len(s)<=65536,"Use a nonempty message up to 65536 characters")
    return s


class RollingNoteStore:
    """Recent local memory. Default is per-instance RAM. A database filename is always explicit."""
    def __init__(self,path=None,max_notes=32):
        self.max_notes=as_int(max_notes,"note capacity",1,100000)
        self.lock=threading.RLock()
        if path is not None:
            path=Path(path).absolute()
            require(not is_link(path),"Choose an unlinked local note database")
        self.conn=sqlite3.connect(":memory:"if path is None else str(path),check_same_thread=False)
        self.conn.execute("PRAGMA trusted_schema=OFF")
        self.conn.execute("CREATE TABLE IF NOT EXISTS workshop_notes (n INTEGER PRIMARY KEY, body TEXT NOT NULL)")

    def write(self,payload):
        _text(payload)
        with self.lock,self.conn:
            self.conn.execute("DELETE FROM workshop_notes WHERE body=?",(payload,))
            self.conn.execute("INSERT INTO workshop_notes(body) VALUES (?)",(payload,))
            self.conn.execute("DELETE FROM workshop_notes WHERE n NOT IN "
                              "(SELECT n FROM workshop_notes ORDER BY n DESC LIMIT ?)",(self.max_notes,))
            return self.conn.execute("SELECT COUNT(*) FROM workshop_notes").fetchone()[0]

    def recall(self,query,top_k=5):
        """Rank distinct notes by token and character-trigram overlap, breaking ties by recency."""
        import unicodedata
        as_int(top_k,"recall count",1)
        def grams(text):
            s=unicodedata.normalize("NFC"," ".join(text.casefold().split()))
            words=set(re.findall(r"\w+",s))
            return {("word",v)for v in words}|{("tri",s[i:i+3])for i in range(len(s)-2)}
        wanted=grams(_text(query))
        scored=[]
        with self.lock:
            for n,text in self.conn.execute("SELECT n,body FROM workshop_notes ORDER BY n DESC LIMIT ?",
                                             (self.max_notes,)):
                tokens=grams(text)
                common=wanted & tokens
                if common:scored.append((len(common)/math.sqrt(len(wanted)*len(tokens)),n,text))
        return [x[-1]for x in sorted(scored,reverse=True)[:top_k]]

    def close(self):
        with self.lock:self.conn.close()

    def __enter__(self):return self
    def __exit__(self,*exc):self.close()


class WspPortShared:
    """Publish immutable JSON snapshots in revision order to one explicitly bound consumer."""
    def __init__(self,receiver=None,*,topic="default"):
        require(receiver is None or callable(receiver),"Pass a function accepting one frame")
        self._receiver=receiver
        self._topic=name_ok(topic)
        self._lock=threading.RLock()
        self._busy=False
        self._state={}
        self._counter=0
        self._head=digest(["workshop.port.v1",self._topic])

    def telemetry(self):
        with self._lock:
            return dict(topic=self._topic,sequence=self._counter,head=self._head,values=_clean(self._state))

    def publish(self,channel,payload,*,after=None):
        """An out-of-date writer or unacknowledged callback does not advance the local state."""
        channel=name_ok(channel)
        payload=_clean(payload)
        require(len(canonical(payload))<=2**20,"Split large messages")
        with self._lock:
            require(not self._busy,"Cannot publish from inside the receiver")
            require(after is None or self._head==after,"Stale live input")
            row=dict(protocol="workshop.port.v1",topic=self._topic,sequence=self._counter+1,
                     parent=self._head,channel=channel,payload=payload)
            row["id"]=digest(row)
            if self._receiver is not None:
                self._busy=True
                try:
                    reply=self._receiver(_clean(row))
                    require(type(reply)is dict and reply.get("accepted")==row["id"],"Live input was not acknowledged")
                finally:self._busy=False
            self._head=row["id"]
            self._counter+=1
            self._state[channel]=payload
            return _clean(row)


class WspLivePortClient:
    """Use a local event stream or your own receiver. No implicit GPU, shared address, key or fixed layer."""
    def __init__(self,port=None,*,width=32,notes=None,receiver=None):
        require(port is None or (isinstance(port,WspPortShared) and receiver is None),
                "Choose one shared port or one explicit receiving function")
        self.port=port or WspPortShared(receiver)
        self.notes=notes
        self.width=as_int(width,"input width",1,65536)

    def read_telemetry(self):
        return self.port.telemetry()

    def push_entrance(self,text,write_note=True,bind_fast_key=None,alpha_override=None):
        from wsp_tools.wsp_live_port import encode_text_vec
        data=dict(text=_text(text),features=encode_text_vec(text,self.width))
        if alpha_override is not None:data["mix"]=[number(x)for x in alpha_override]
        if bind_fast_key is not None:data["key"]=name_ok(bind_fast_key)
        receipt=self.port.publish("entrance",data)
        if write_note and self.notes is not None:self.notes.write(text)
        return receipt

    def push_code_syntax(self,paren,bracket,brace,indent,in_str,in_code,unclosed_tag,verify_pending=0):
        values=[paren,bracket,brace,indent,in_str,in_code,unclosed_tag,verify_pending]
        require(all(type(x)in(int,bool)and abs(x)<=2**31-1 for x in values),"Invalid syntax counters")
        return self.port.publish("syntax",list(map(int,values)))

    def submit_calc3d(self,op_name,a,b=0.,*,expected=None):
        operation={"+":"add","-":"sub","*":"mul","/":"div","SQRT":"sqrt"}.get(op_name,op_name)
        require(operation in ("add","sub","mul","div","sqrt"),"Unknown arithmetic operation")
        x,y=number(a),number(b)
        require(not(operation=="div" and y==0 or operation=="sqrt" and x<0),"Invalid arithmetic domain")
        result={"add":lambda:x+y,"sub":lambda:x-y,"mul":lambda:x*y,
                "div":lambda:x/y,"sqrt":lambda:math.sqrt(x)}[operation]()
        if expected is not None:
            require(math.isclose(result,number(expected),rel_tol=1e-12,abs_tol=1e-15),
                    "Calculation differs from the independent Decimal check")
        return self.port.publish("arithmetic",dict(operation=operation,a=x,b=y,result=number(result)))

    def arm_sim_body(self,x=0.,y=10.,z=0.,vx=5.,vy=0.,vz=0.,mass=1.,drag=0.,gravity=9.81):
        require(number(mass)>0 and number(drag)>=0,"Invalid simulation parameters")
        return self.port.publish("body",dict(position=list(map(number,[x,y,z])),velocity=list(map(number,[vx,vy,vz])),
                    mass=mass,drag=drag,gravity=number(gravity)))

    def tune_knobs(self,updates):
        require(type(updates)is dict and updates,"Provide named numeric updates")
        before=self.port.telemetry()
        values=before["values"].get("parameters",{})
        values.update({name_ok(k):number(v) for k,v in updates.items()})
        return self.port.publish("parameters",values,after=before["head"])


class WspInlineCoProcessor:
    """Dispatch bounded, named diagnostics. Arbitrary Python and shell commands are unsupported.

    Extra handlers must be registered by a trusted operator with a separate
    verification callback before strict evaluation. Bind a scheduler or source
    index only when its data is appropriate for the caller.
    """
    def __init__(self,port_client=None,two_pass_strict=True):
        self.port=port_client or WspLivePortClient()
        self.strict=two_pass_strict
        self.scheduler=self.drag=None
        self.handlers={}

    def bind_scheduler(self,scheduler):self.scheduler=scheduler
    def bind_drag(self,drag_engine):self.drag=drag_engine

    def register(self,tag,handler,*,verify=None):
        name_ok(tag)
        require(tag not in ("calc","syntax","timer","stages","stage","note","recall","search"),"Name already in use")
        require(re.fullmatch("[a-z][a-z0-9_]{0,47}",tag)and callable(handler) and
                (verify is None or callable(verify)) and tag not in self.handlers,"Invalid or duplicate binding")
        self.handlers[tag]=(handler,verify)

    def execute_tag(self,tag,payload,strict_two_pass=None):
        """Return a structured observation with explicit verification state."""
        from wsp_tools.wsp_live_port import _calc_parts,compute_code_syntax_state
        _text(payload)
        strict=self.strict if strict_two_pass is None else strict_two_pass
        require(type(strict)is bool,"Choose a boolean verification policy")
        verified=False
        if tag=="calc":
            expression=_calc_parts(payload)
            require(expression,"Use a single bounded binary operation or square root")
            operation,left,right=expression
            x,y=float(left),float(right)
            # Decimal arithmetic checks the result before publishing any event.
            from decimal import Decimal,localcontext
            with localcontext() as ctx:
                ctx.prec=50
                u,v=Decimal(left),Decimal(right)
                require(max(abs(u),abs(v))<=1e12 and (operation!="/" or abs(v)>Decimal("1e-12")),"Use bounded operands and a nonzero divisor")
                ops={"+":lambda:u+v,"-":lambda:u-v,"*":lambda:u*v,"/":lambda:u/v,
                     "sqrt":lambda:u.sqrt()}
                require(operation in ops and not (operation=="sqrt" and u<0),"Invalid operation")
                ideal=number(float(ops[operation]()))
            result=self.port.submit_calc3d(operation,x,y,expected=ideal)["payload"]["result"]
            verified=math.isclose(result,ideal,rel_tol=1e-12,abs_tol=1e-15)
        elif tag=="syntax":
            state=compute_code_syntax_state(payload)
            result=self.port.push_code_syntax(*state)["payload"]
        elif tag in ("timer","stages","stage"):
            require(self.scheduler is not None,"Bind an explicit scheduler")
            result=getattr(self.scheduler,"handle_"+tag+"_tag")(payload)
        elif tag=="note":
            require(self.port.notes is not None,"No note store is attached")
            result=self.port.notes.write(payload)
        elif tag=="recall":
            require(self.port.notes is not None,"No note store is attached")
            result=self.port.notes.recall(payload)
        elif tag=="search":
            require(self.drag is not None,"No source index is attached")
            result=self.drag.sweep(payload)
        elif tag in self.handlers:
            handler,check=self.handlers[tag]
            require(not strict or check is not None,"Provide an independent verifier")
            result=_clean(handler(payload))
            if check:verified=check(payload,_clean(result))is True
        else:raise WorkshopError("Unsupported diagnostic. No arbitrary command execution.")
        if strict and (tag=="calc"or tag in self.handlers):
            require(verified,"Result failed the independent check")
        return _clean(dict(tag=tag,result=result,verified=verified))
