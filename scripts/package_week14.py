from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile
import hashlib
import json


ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / 'labs/week14_matmul'
REPORT = ROOT / 'output/week14/2024141460445-许盛凯-第14讲-矩阵运算性能探究-实验报告.pdf'
MAX_BYTES = 300_000_000
CONFIGS = ('cores5_base128', 'cores20_base64', 'cores20_base128', 'cores20_base128x256')
REFERENCE_CONFIG = 'cores20_base128'


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def duplicate_outputs():
    results = LAB / 'results'
    reference = results / REFERENCE_CONFIG / 'output.bin'
    reference_hash = sha256(reference)
    duplicates = set()
    for config in CONFIGS:
        directory = results / config
        output = directory / 'output.bin'
        record = json.loads((directory / 'verification.json').read_text(encoding='utf-8'))
        if not record['passed'] or record['failed_elements'] != 0:
            raise ValueError(f'{config} did not pass verification')
        digest = reference_hash if output == reference else sha256(output)
        if output.stat().st_size != record['bytes_per_tensor'] or digest != record['output_sha256']:
            raise ValueError(f'{output} does not match the recorded verification')
        if digest != reference_hash:
            raise ValueError(f'{output} differs from {reference} and cannot be deduplicated')
        if output != reference:
            duplicates.add(output)
    return duplicates


def main():
    duplicates = duplicate_outputs()
    files = {REPORT.name: REPORT}
    for path in LAB.rglob('*'):
        if not path.is_file() or path in duplicates:
            continue
        relative = path.relative_to(LAB)
        if any(part.startswith('build_') or part in {'build', '__pycache__', 'CMakeFiles'}
               for part in relative.parts):
            continue
        if path.name == '.DS_Store' or path.suffix in {'.pyc', '.o', '.so', '.a'}:
            continue
        if path.suffix in {'.pem', '.key', '.docx', '.doc'} or path.name in {'ssh_config', 'known_hosts'}:
            raise ValueError(f'Unexpected file in submission: {path}')
        files[f'Matmul实验工程/{relative.as_posix()}'] = path

    if 'Matmul实验工程/scripts/restore_outputs.py' not in files:
        raise FileNotFoundError('scripts/restore_outputs.py is required to restore the duplicate outputs')
    hashes = {name: sha256(path) for name, path in sorted(files.items())}
    manifest = ''.join(f'{digest}  {name}\n' for name, digest in hashes.items())
    destination = REPORT.with_suffix('.zip')
    with TemporaryDirectory(prefix='.week14-package-', dir=destination.parent) as working:
        archive_path = Path(working) / destination.name
        with ZipFile(archive_path, 'w', ZIP_DEFLATED, compresslevel=6) as archive:
            for name, path in sorted(files.items()):
                archive.write(path, name)
            archive.writestr('SHA256SUMS.txt', manifest)

        size = archive_path.stat().st_size
        if size >= MAX_BYTES:
            raise ValueError(f'Submission ZIP is {size:,} bytes and exceeds the upload limit')
        with ZipFile(archive_path) as archive:
            for name, digest in hashes.items():
                with archive.open(name) as stream:
                    if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
                        raise ValueError(f'Archive checksum mismatch: {name}')
            if archive.read('SHA256SUMS.txt').decode('utf-8') != manifest:
                raise ValueError('Archive manifest mismatch')
        archive_path.replace(destination)

    print(f'{destination}\n{len(files) + 1} files, {size:,} bytes, all SHA-256 checks passed')


if __name__ == '__main__':
    main()
