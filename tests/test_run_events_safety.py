import sys

import pytest

from recon import cli


@pytest.mark.parametrize('which', ['config', 'video', 'package', 'new-package', 'partial', 'output', 'symlink', 'hardlink', 'unrelated'])
def test_do_not_truncate_or_create_conflicting_event_file(tmp_path, monkeypatch, which):
    config = tmp_path / 'c.yaml'
    video = tmp_path / 'input.mov'
    package = tmp_path / 'package.f2t'
    event = tmp_path / 'events'
    config.write_text('video: input.mov\noutput: out\n')
    video.write_bytes(b'{"event":"finished","ok":true}\n')
    if which in ('config', 'video', 'package', 'new-package'):
        event = {'config': config, 'video': video}.get(which, package)
    if which == 'partial':
        event = tmp_path / 'package.f2t.partial'
    if which == 'output':
        event = tmp_path / 'out'
    if which == 'package':
        package.write_bytes(b'old package')
    if which == 'unrelated':
        event.write_bytes(b'not an event log')
    if which == 'symlink':
        event.symlink_to(video)
    if which == 'hardlink':
        import os

        os.link(video, event)
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    monkeypatch.setattr(cli, 'run', lambda *a: pytest.fail('unsafe call reached reconstruction'))
    monkeypatch.setattr(sys, 'argv', ['recon', 'run', '--config', str(config), '--events', str(event), '--package', str(package)])
    with pytest.raises(SystemExit) as caught:
        cli.main()
    assert caught.value.code == 2
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before
