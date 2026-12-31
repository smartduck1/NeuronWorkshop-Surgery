"""Compile bounded arithmetic into neural stack instructions and audit observed results.

Use compile_rpn with a scientific ALU. Use check_observations on an independent
result vector before routing it. This never replaces a prediction with a reference.
"""
from __future__ import annotations

import math
import re
import numpy as np
from .common import require

_TOKEN=re.compile(r"\s*(?:(\d+(?:\.\d*)?(?:[eE][+\-]?\d+)?|\.\d+(?:[eE][+\-]?\d+)?)|([A-Za-z_][A-Za-z0-9_]*)|(\*\*|[+\-*/^()]))")
_CONSTANTS={"pi":math.pi,"e":math.e,"tau":math.tau}
_UNARY={"ln":np.log,"log":np.log,"sqrt":np.sqrt,"sin":np.sin,"cos":np.cos,"abs":np.abs,"exp":np.exp,"u-":np.negative}
_BINARY={"+":np.add,"-":np.subtract,"*":np.multiply,"/":np.divide}
_FUNCTIONS=(set(_UNARY)-{"u-"})|{"tan"}
_PRECEDENCE={"+":10,"-":10,"*":20,"/":20,"^":40,"**":40}


def _tokens(text):
    require(isinstance(text,str) and 0<len(text)<=4096,"Use a short arithmetic expression")
    text=text.strip().lower().replace("×","*").replace("÷","/").replace("−","-")
    text=re.sub(r"^(?:y|[a-z]\s*\(\s*x\s*\))\s*=\s*","",text).removesuffix("=").strip()
    pos=0
    tokens=[]
    while pos<len(text):
        match=_TOKEN.match(text,pos)
        require(match is not None, f"Unexpected symbol at offset {pos}")
        pos=match.end()
        value=match[match.lastindex]
        kind=("number","name","operator")[match.lastindex-1]
        if tokens:
            pk,pv=tokens[-1]
            if pk=="number"and kind=="number":
                raise ValueError("Use an operator between numbers")
            if (pk=="number" or pk=="name" and pv not in _FUNCTIONS or pv==")")and(kind in ("number","name")or value=="("):
                tokens.append(("operator","*"))
        tokens.append((kind,value))
        require(len(tokens)<=128,"Expression exceeds token budget")
    return tokens+[("end","")]


def _power(left,right):
    # Preserve both full operand trees. Applying ln to the exponent reverses
    # the operands when the exponent is a compound expression.
    literal=right[0][1] if len(right)<=2 and right[0][0]=="PUSH"else None
    if len(right)==2 and right[1][0]!="u-":
        literal=None
    if literal is not None and literal.is_integer() and 1<=literal<=16:
        code=list(left)
        for bit in bin(int(literal))[3:]:
            code.extend([("DUP",None),("*",None)])
            if bit=="1":
                code.extend(left+[("*",None)])
        return [("PUSH",1.)]+code+[("/",None)] if len(right)==2 else code
    return left+[("ln",None)]+right+[("*",None),("exp",None)]


def compile_rpn(expression, *, max_ops=27,max_stack=8):
    """Compile conventional precedence, including right-associative powers.

    General exponents use log and exp on positive bases. Integer powers from
    one to sixteen and their negatives use multiplication and reciprocal.
    Functions require parentheses. Inputs are constants or the variable x.
    """
    tokens=_tokens(expression)
    pos=0

    def parse(min_precedence):
        nonlocal pos
        kind,value=tokens[pos]
        pos+=1
        if value in ("-","+"):
            code=parse(30)+([("u-",None)] if value=="-" else [])
        elif kind=="number":
            code=[("PUSH",float(value))]
        elif value in _CONSTANTS:
            code=[("PUSH",_CONSTANTS[value])]
        elif value=="x":
            code=[("PUSH_X",None)]
        elif value=="("or value in _FUNCTIONS:
            if value!="(":
                require(tokens[pos][1]=="(","Functions require parentheses")
                pos+=1
            code=parse(0)
            require(tokens[pos][1]==")","Unbalanced parentheses")
            pos+=1
            if value=="tan":
                code=code+[("sin",None)]+code+[("cos",None),("/",None)]
            elif value!="(":
                code.append((value,None))
        else:
            raise ValueError("Expected a number, x, a supported constant or function")
        require(len(code)<=max_ops,"Expression exceeds ALU instruction budget")
        while _PRECEDENCE.get(op:=tokens[pos][1],-1)>=min_precedence:
            pos+=1
            is_power=op in ("^","**")
            rhs=parse(_PRECEDENCE[op]+(0 if is_power else 1))
            code=_power(code,rhs)if is_power else code+rhs+[(op,None)]
            require(len(code)<=max_ops,"Expression exceeds ALU instruction budget")
        return code
    code=parse(0)
    require(pos==len(tokens)-1,"Trailing tokens or mismatched parentheses")
    validate_rpn(code,max_ops=max_ops,max_stack=max_stack)
    return code


def validate_rpn(code,*,max_ops=27,max_stack=8):
    """Reject unsupported opcodes, stack overflow and malformed tapes before encoding."""
    require(0<len(code)<=max_ops,"Invalid program length")
    depth=0
    for op,arg in code:
        if op=="PUSH":
            require(type(arg)in (float,int) and abs(arg)<=float(np.finfo(np.float32).max),"Nonfinite or oversized literal")
        else:
            require(arg is None,"Unexpected instruction value")
        if op in ("PUSH","PUSH_X"):
            depth+=1
        elif op in _BINARY:
            require(depth>=2,"Missing binary operand")
            depth-=1
        else:
            require(op=="DUP"or op in _UNARY,"Unsupported operation")
            require(depth>=1,"Missing operand")
            depth+=int(op=="DUP")
        require(depth<=max_stack,"Expression exceeds ALU stack capacity")
    require(depth==1,"Expected one result")


def check_observations(code,inputs,observed,*,atol=2e-5,rtol=3e-5):
    """Compare the neural circuit to an independent numerical replay, returning a validity mask.

    Domain errors invalidate an example even if a later operation would hide it.
    This is a diagnostic only. The caller must keep the original circuit result.
    """
    validate_rpn(code)
    x=np.asarray(inputs,dtype=np.float64)
    y=np.asarray(observed,dtype=np.float64)
    require(x.shape==y.shape and x.size,"Supply one observation per input")
    require(0<=atol<math.inf and 0<=rtol<math.inf,"Invalid tolerance")
    valid=np.isfinite(x)&np.isfinite(y)
    stack=[]
    with np.errstate(all="ignore"):
        for op,arg in code:
            if op=="PUSH":
                stack.append(np.float64(arg))
            elif op=="PUSH_X":
                stack.append(x)
            elif op=="DUP":
                stack.append(stack[-1])
            elif op in _BINARY:
                b=stack.pop()
                stack[-1]=_BINARY[op](stack[-1],b)
            else:
                stack[-1]=_UNARY[op](stack[-1])
            valid=valid & np.isfinite(stack[-1])
        return valid & np.isclose(y,stack[-1],atol=atol,rtol=rtol)
