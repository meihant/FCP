"""Run the separate OpenFActScore pipeline with the experiment's explicit scoring options."""
import argparse
import subprocess
import sys


def main():
    """Invoke the installed upstream scorer with caller-selected model and resource paths."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',required=True)
    parser.add_argument('--afg-model',required=True,help='Atomic-fact generator model directory')
    parser.add_argument('--afv-model',required=True,help='Atomic-fact verifier model directory')
    parser.add_argument('--data-dir',required=True)
    parser.add_argument('--model-dir',required=True)
    parser.add_argument('--cache-dir',required=True)
    parser.add_argument('--gamma',type=int,default=10)
    args=parser.parse_args()
    subprocess.run([sys.executable,'-m','factscore.factscorer','--input_path',args.input,
        '--afg_model',args.afg_model,'--afv_model',args.afv_model,'--is_npm',
        '--data_dir',args.data_dir,'--model_dir',args.model_dir,'--cache_dir',args.cache_dir,
        '--gamma',str(args.gamma),'--abstain_detection_type','generic','--verbose'],check=True)


if __name__=='__main__':
    main()
