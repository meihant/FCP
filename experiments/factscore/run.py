"""Run one FActScore stage using a pinned local experiment configuration."""
import argparse
import importlib
import os
import protocol


def main():
    """Dispatch a preparation, generation, scoring or reporting stage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--stage', required=True, choices=['assets', 'pin', 'import-inputs',
        'evidence', 'extract', 'anonymize', 'generate', 'score-smoke', 'score', 'report'])
    parser.add_argument('--model', help='Configured model name; required for generation and scoring')
    args = parser.parse_args()
    # vLLM extraction needs compilation; Gemma scoring retains the protocol's
    # Dynamo-disabled default. Set this before importing any GPU dependencies.
    if args.stage == 'extract':
        os.environ['TORCHDYNAMO_DISABLE'] = '0'
    protocol.configure(args.config)
    if args.stage in ('generate', 'score-smoke', 'score'):
        names = [m['name'] for m in protocol.MODELS]
        if args.model not in names:
            parser.error('--model must be one of: ' + ', '.join(names))
        index = names.index(args.model)
    elif args.model:
        parser.error('--model is only used for generate/score-smoke/score')
    if args.stage == 'assets':
        importlib.import_module('prepare_assets').main()
        return
    if args.stage == 'pin':
        protocol.pin()
        return
    protocol.verify_lock()
    if args.stage in ('evidence', 'extract', 'anonymize', 'import-inputs'):
        module = importlib.import_module('prepare_inputs')
        getattr(module, args.stage.replace('-', '_'))()
    elif args.stage == 'generate':
        importlib.import_module('generate_biographies').run(index)
    elif args.stage in ('score', 'score-smoke'):
        importlib.import_module('score_biographies').score(index, smoke=args.stage == 'score-smoke')
    else:
        importlib.import_module('report').main()


if __name__ == '__main__':
    main()
