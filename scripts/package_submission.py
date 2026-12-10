"""Export committed source/configuration/docs without experimental data or Git history."""
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE_SUFFIXES = {
    '.py', '.pyi', '.pyx', '.pxd', '.c', '.h', '.cpp', '.hpp', '.java', '.kt',
    '.sh', '.bash', '.bat', '.ps1', '.gradle', '.properties', '.xml', '.xsd',
    '.json', '.yaml', '.yml', '.toml', '.ini', '.cfg', '.txt', '.md', '.rst',
    '.html', '.css', '.js', '.ts', '.tex', '.sty', '.bib', '.cmake', '.in', '.lock',
}
SOURCE_NAMES = {
    'LICENSE', 'NOTICE', 'COPYING', 'AUTHORS', 'Makefile', 'Dockerfile',
    'MANIFEST.in', 'gradlew', 'gradlew.bat', '.gitignore', '.gitattributes',
    '.gitmodules', '.dockerignore', '.readthedocs.yml',
}
# This tab-separated file lists task/scene IDs, not observations or labels.
EXACT_FILES = {'benchmarks/mcu-guide-ablation/case_ids.tsv'}
EXCLUDED_PARTS = {
    '.git', '.venv', '__pycache__', '.pytest_cache', 'node_modules',
    'runs', 'outputs', 'output', 'logs', 'temp', 'dist',
}


def include_source(name):
    path = PurePosixPath(name)
    if path.is_absolute() or '..' in path.parts or any(p in EXCLUDED_PARTS for p in path.parts):
        return False
    return (name in EXACT_FILES or path.suffix.lower() in SOURCE_SUFFIXES
            or path.name in SOURCE_NAMES or path.name.startswith(('LICENSE.', 'NOTICE.')))


def git(*args):
    return subprocess.check_output(['git', '-C', str(ROOT), *args])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'dist/Minecraft-GenAI-code.zip')
    args = parser.parse_args()
    commit = git('rev-parse', 'HEAD').decode().strip()
    if git('status', '--porcelain', '--untracked-files=no').strip():
        parser.error('Commit tracked changes before packaging; the archive is exported from HEAD.')
    output = args.output.expanduser().resolve()
    if output.exists():
        parser.error(f'Output already exists: {output}; choose a new path.')
    source = zipfile.ZipFile(io.BytesIO(git('archive', '--format=zip', commit)))
    entries, excluded = [], []
    for info in source.infolist():
        if info.is_dir():
            continue
        if not include_source(info.filename):
            excluded.append(info.filename)
            continue
        data = source.read(info)
        # Fail closed if a supposedly textual source is a binary or an LFS pointer.
        if b'\x00' in data or data.startswith(b'version https://git-lfs.github.com/spec/'):
            raise ValueError(f'Non-source payload at {info.filename}')
        data.decode('utf-8-sig')
        entries.append((info, data))
    required = {'README.md', 'LICENSE', 'scripts/package_submission.py',
                'experiments/adaptive_guidance/mcu.py',
                'experiments/effect_control/action_sft/train_actions.py',
                'benchmarks/mcu-guide-ablation/selected.py'}
    if not required <= {info.filename for info, _ in entries}:
        raise ValueError('Required submission entry points are missing')
    manifest = {
        'source_commit': commit,
        'scope': 'Tracked source, configuration, documentation and licenses; external assets excluded.',
        'files': {info.filename: hashlib.sha256(data).hexdigest() for info, data in entries},
        'excluded_paths': excluded,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
        for info, data in entries:
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, data)
        info = zipfile.ZipInfo('SUBMISSION.json', entries[0][0].date_time)
        info.compress_type = zipfile.ZIP_DEFLATED
        info.external_attr = 0o100644 << 16
        archive.writestr(info, json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'output': str(output), 'commit': commit, 'files': len(entries),
                      'excluded': len(excluded), 'bytes': output.stat().st_size,
                      'sha256': hashlib.sha256(output.read_bytes()).hexdigest()}, indent=2))


if __name__ == '__main__':
    main()
