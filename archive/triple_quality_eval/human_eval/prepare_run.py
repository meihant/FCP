"""Create a portable evaluation run from the released 60-document consensus gold set."""
import argparse
import json
from pathlib import Path
import shutil
from triples_extraction_pipeline.corpus_io import sha256, write_json


def prepare_run(output):
    """Copy only final annotations, source passages, and model metadata into a fresh run."""
    source=Path(__file__).resolve().parent/'data'
    output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    for name in ['gold','texts']:
        shutil.copytree(source/name,output/name)
    manifest=json.loads((source/'manifest.json').read_text())
    for identifier,digest in manifest['gold_sha256'].items():
        if sha256(output/'gold'/f'{identifier}_gold.tsv')!=digest:
            raise ValueError('Released gold checksum mismatch')
    write_json(output/'manifest.json',manifest)
    (output/'predictions').mkdir()
    return manifest


def main():
    """Prepare a fresh quality-evaluation directory, optionally downloading extractor models."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--download-models',action='store_true')
    parser.add_argument('--model-root',type=Path,default=Path('models'))
    args=parser.parse_args()
    manifest=prepare_run(args.output)
    if args.download_models:
        from huggingface_hub import HfApi, snapshot_download
        status={}
        for model in manifest['models']:
            revision=HfApi().model_info(model['repo_id']).sha
            snapshot_download(model['repo_id'],revision=revision,local_dir=args.model_root/model['model'])
            status[model['model']]={'repo_id':model['repo_id'],'revision':revision}
            write_json(args.output/'model_download_status.json',status)
    print(json.dumps({'documents':len(manifest['documents']),'gold_triples':manifest['gold_triples'],'extractor_models':len(manifest['models'])}))


if __name__=='__main__':
    main()
