"""Validate an audited FLOP budget without substituting tokens or steps."""
import argparse
import json
from pathlib import Path


def validate_budget(budget):
    """Require a valid source prefix and the nearest audited integer update."""
    assert budget['passed']
    anchor,start,chosen=(budget[k] for k in ('anchor','vanilla_4b','nearest'))
    nearest=min([budget['vanilla_lower'],budget['vanilla_upper']],key=lambda x:abs(x['flops']-anchor['flops']))
    assert chosen==nearest and start['step']<chosen['step']
    assert start['flops']<anchor['flops']
    assert chosen['step']-start['step']==budget['additional_steps']
    assert chosen['flops']-start['flops']==budget['additional_flops']
    return budget


def main():
    """Validate the audit and copy its exact budget to an output JSON."""
    parser=argparse.ArgumentParser()
    parser.add_argument('--audit',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    args.out.write_text(json.dumps(validate_budget(json.loads(args.audit.read_text())),indent=2)+'\n')

if __name__=='__main__': main()
