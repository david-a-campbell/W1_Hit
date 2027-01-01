"""Import a GitHub-secret Developer ID certificate into a temporary CI keychain."""
import base64
import os
from pathlib import Path
import re
import secrets
import subprocess
import tempfile


def run(*args):
    result = subprocess.run(args, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError('Apple signing setup failed: ' + result.stdout)
    return result.stdout


def main():
    encoded = os.environ.get('MACOS_CERTIFICATE_P12')
    if not encoded:
        print('No Developer ID certificate configured; building unsigned artifacts.')
        return
    folder = Path(tempfile.mkdtemp(prefix='w1-hit-signing-'))
    cert = folder / 'developer-id.p12'
    cert.write_bytes(base64.b64decode(encoded))
    cert.chmod(0o600)
    keychain = str(folder / 'build.keychain-db')
    password = secrets.token_urlsafe(32)
    run('security', 'create-keychain', '-p', password, keychain)
    run('security', 'set-keychain-settings', '-lut', '21600', keychain)
    run('security', 'unlock-keychain', '-p', password, keychain)
    run('security', 'import', str(cert), '-k', keychain, '-P', os.environ['MACOS_CERTIFICATE_PASSWORD'], '-T', '/usr/bin/codesign')
    run('security', 'set-key-partition-list', '-S', 'apple-tool:,apple:,codesign:', '-s', '-k', password, keychain)
    existing = re.findall(r'"([^"]+)"', run('security', 'list-keychains', '-d', 'user'))
    run('security', 'list-keychains', '-d', 'user', '-s', keychain, *existing)
    identities = run('security', 'find-identity', '-v', '-p', 'codesigning', keychain)
    matches = re.findall(r'"(Developer ID Application:[^"]+)"', identities)
    if len(matches) != 1:
        raise RuntimeError('Exactly one Developer ID Application identity is required')
    team = os.environ.get('APPLE_TEAM_ID')
    if team and not matches[0].endswith('(' + team + ')'):
        raise RuntimeError('Developer ID certificate does not match APPLE_TEAM_ID')
    with open(os.environ['GITHUB_ENV'], 'a') as output:
        output.write('MACOS_SIGN_IDENTITY=' + matches[0] + '\n')
    cert.unlink()
    print('Developer ID Application signing configured for this build.')


if __name__ == '__main__':
    main()
