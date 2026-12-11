"""Portable staged entrypoint for the matched noisy-evidence experiment."""
import argparse
import importlib
import protocol

def main():
    """Dispatch one explicit stage after binding its frozen experiment config."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--stage', required=True, choices=['pin', 'prepare', 'rerank', 'extract', 'cohort', 'evaluate', 'report'])
    parser.add_argument('--method', choices=protocol.METHODS)
    args = parser.parse_args()
    if args.method and args.stage != 'evaluate':
        parser.error('--method is only valid for evaluate')
    if args.stage == 'pin':
        protocol.pin_config(args.config)
        return
    protocol.configure(args.config)
    protocol.verify_config()
    stages = {'prepare': 'prepare_evidence', 'rerank': 'rank_passages', 'extract': 'extract_facts'}
    if args.stage in stages:
        importlib.import_module(stages[args.stage]).main()
    else:
        benchmark = importlib.import_module('run_benchmark')
        if args.stage == 'cohort':
            benchmark.select_cohort()
        elif args.stage == 'report':
            benchmark.report()
        else:
            for method in [args.method] if args.method else protocol.METHODS:
                benchmark.evaluate_method(method)
if __name__ == '__main__':
    main()
