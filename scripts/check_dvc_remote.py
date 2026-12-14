"""Diagnose the S3 DVC remote (Backblaze B2) without printing any secret.

    python scripts/check_dvc_remote.py [remote_name]

Reads the merged DVC configuration (.dvc/config + .dvc/config.local), then shows which
buckets the access key can see and whether the configured bucket answers.
"""
import sys
from urllib.parse import urlsplit

import botocore.session
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from dvc.repo import Repo


def main(name='b2'):
    remote = Repo().config['remote'][name]
    url = urlsplit(remote['url'])
    bucket, prefix = url.netloc, url.path.strip('/')
    endpoint = remote.get('endpointurl')
    key_id = remote.get('access_key_id')
    print(f'remote      : {name}')
    print(f'bucket      : {bucket!r}  (prefix {prefix!r})')
    print(f'endpoint    : {endpoint}')
    print(f'key id      : {key_id[:6] + "..." if key_id else "MISSING (dvc remote modify --local)"}')
    print(f'secret key  : {"set" if remote.get("secret_access_key") else "MISSING"}')
    if not key_id or not remote.get('secret_access_key'):
        return 1
    region = (urlsplit(endpoint).hostname or '').split('.')[1] if endpoint else None
    client = botocore.session.get_session().create_client(
        's3', endpoint_url=endpoint, region_name=region,
        aws_access_key_id=key_id, aws_secret_access_key=remote['secret_access_key'],
        # Same setting as DVC: True, False or a CA bundle path (TLS-inspecting networks).
        verify=remote.get('ssl_verify', True),
        config=Config(request_checksum_calculation='when_required',
                      response_checksum_validation='when_required'))
    try:
        names = [b['Name'] for b in client.list_buckets()['Buckets']]
        print(f'buckets visible with this key: {names}')
    except ClientError as error:
        print(f'list_buckets: {error.response["Error"]["Code"]} - {error.response["Error"].get("Message")}')
    except BotoCoreError as error:
        print(f'network/SSL problem, the endpoint was not reached: {error}')
        return 1
    try:
        client.head_bucket(Bucket=bucket)
        print(f'OK: bucket {bucket!r} reachable with this key')
        return 0
    except ClientError as error:
        print(f'head_bucket({bucket!r}): {error.response["Error"]["Code"]}')
        return 1


if __name__ == '__main__':
    sys.exit(main(*sys.argv[1:]))
