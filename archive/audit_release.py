"""Audit release source, documentation coverage, and accidental environment metadata."""
import argparse
import ast
import io
from pathlib import Path
import re
import tokenize

IGNORED={'.git','__pycache__','.venv','cache','runs','outputs','models','dist'}
TEXT_SUFFIXES={'.py','.md','.txt','.toml','.json','.jsonl','.tsv','.yaml','.yml','.sh','.jinja'}
PATTERNS={
    'server_path':re.compile(r'/(?:cluster|scratch|netscratch|home)/'),
    'private_key':re.compile('-----BEGIN '+r'(?:RSA |OPENSSH |EC )?PRIVATE KEY-----'),
    'hf_token':re.compile('hf_'+r'[A-Za-z0-9]{20,}'),
    'github_token':re.compile('gh[pousr]_'+r'[A-Za-z0-9]{20,}'),
    'cluster_configuration':re.compile(r'#SBATCH\s+--(?:account|partition)'),
}


def source_files(root):
    """Enumerate releasable files while excluding generated caches and repository metadata."""
    for path in sorted(root.rglob('*')):
        relative=path.relative_to(root)
        if any(part in IGNORED or part.startswith('.venv') or part.endswith('.egg-info') for part in relative.parts):
            continue
        if path.is_file() or path.is_symlink():
            yield path


def audit(root, deny_terms=()):
    """Return location-only findings without printing potential credential values."""
    findings=[]
    counts={'files':0,'python_files':0,'functions':0}
    for path in source_files(root):
        relative=str(path.relative_to(root))
        counts['files']+=1
        if path.is_symlink():
            findings.append(dict(file=relative,issue='symlink'))
            continue
        if path.suffix not in TEXT_SUFFIXES and path.name not in {'LICENSE','.gitignore','.gitattributes'}:
            findings.append(dict(file=relative,issue='unexpected_file_type'))
            continue
        text=path.read_text(encoding='utf-8')
        for name,pattern in PATTERNS.items():
            for match in pattern.finditer(text):
                findings.append(dict(file=relative,line=text.count('\n',0,match.start())+1,issue=name))
        for term in deny_terms:
            if term.casefold() in (relative+'\n'+text).casefold():
                findings.append(dict(file=relative,issue='caller_supplied_identity_term'))
        if path.suffix=='.py':
            counts['python_files']+=1
            try:
                tree=ast.parse(text)
                compile(tree,relative,'exec')
            except SyntaxError as error:
                findings.append(dict(file=relative,line=error.lineno,issue='syntax'))
                continue
            for node in ast.walk(tree):
                if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)):
                    counts['functions']+=1
                    if not ast.get_docstring(node):
                        findings.append(dict(file=relative,line=node.lineno,issue='missing_function_docstring'))
                if isinstance(node,(ast.Module,ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef)):
                    if re.search('[\u4e00-\u9fff]',ast.get_docstring(node) or ''):
                        findings.append(dict(file=relative,line=getattr(node,'lineno',1),issue='non_english_docstring'))
            for token in tokenize.generate_tokens(io.StringIO(text).readline):
                if token.type==tokenize.COMMENT and re.search('[\u4e00-\u9fff]',token.string):
                    findings.append(dict(file=relative,line=token.start[0],issue='non_english_comment'))
    return counts,findings


def main():
    """Audit the checkout and fail if source or anonymity findings remain."""
    import json
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--deny-term',action='append',default=[],help='Additional private identity string; never committed')
    args=parser.parse_args()
    counts,findings=audit(args.root,args.deny_term)
    print(json.dumps(dict(counts,findings=findings),indent=2))
    raise SystemExit(bool(findings))


if __name__=='__main__':
    main()
