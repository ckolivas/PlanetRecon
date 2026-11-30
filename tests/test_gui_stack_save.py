"""Stack asks where to save its image, then saves the completed stack there."""
import os
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile

from planetrecon.export import ExportConfig, check_destination, parse_tiff_description
from planetrecon.io.ser import write_ser
from planetrecon.jobs import result_payload
from test_gui_batch import small_frames
from test_w14 import gui, pump, result


@pytest.fixture
def stack(gui, tmp_path, monkeypatch):
    """A window with a capture open, and scripted answers to the save prompts."""
    from PySide6.QtWidgets import QFileDialog, QMessageBox
    app, win = gui
    y, x = np.indices((48, 48))
    frame = (1000*np.exp(-((x-24)**2+(y-24)**2)/90)*(1+.1*np.cos(x))).astype('u2')
    win.path = write_ser(tmp_path / 'Jup.ser', np.repeat(frame[None], 12, axis=0))
    small_frames(win)
    win.controls.fields['cadence_s'].setText('0.1')
    out = tmp_path / 'out'
    out.mkdir()
    win.last_directory = str(out)
    win._buttons()

    # Answers (a file of None keeps the suggested name), and what was asked.
    prompts = SimpleNamespace(files=[], replace=[], asked=[], questions=[], warnings=[])

    def choose(parent, title, suggested, *args, **kwargs):
        prompts.asked.append((title, suggested))
        answer = prompts.files.pop(0)
        return (suggested if answer is None else str(answer)), ''

    def question(parent, title, text, *args):
        prompts.questions.append(text)
        return QMessageBox.StandardButton.Yes if prompts.replace.pop(0) else QMessageBox.StandardButton.No
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', choose)
    monkeypatch.setattr(QMessageBox, 'question', question)
    monkeypatch.setattr(QMessageBox, 'warning', lambda parent, title, text, *a: prompts.warnings.append(text))

    def run():
        win._stack()
        pump(app, lambda: win.job is None and win.run_stage is None and win.export_worker is None
             and win.failed_save is None, timeout=30)
    return app, win, out, prompts, run


def images(folder):
    return sorted(p for p in folder.iterdir() if p.suffix in ('.tif', '.png') and '.coverage.' not in p.name)


def test_stack_saves_under_the_suggested_name_with_its_quality(stack):
    app, win, out, prompts, run = stack
    assert not hasattr(win, 'save_btn')
    prompts.files = [None]
    run()
    assert not win.error.text() and not win.last_result.incomplete
    assert prompts.asked == [('Save stacked image as', str(out / 'Jup-planetrecon.tif'))] and not prompts.questions
    saved, = images(out)
    assert saved.name.startswith('Jup-planetrecon-n12-q') and '-snr' in saved.name
    assert 'Saved' in win.save_status.text() and str(saved) in win.save_status.text()
    with tifffile.TiffFile(saved) as tif:
        image, metadata = tif.pages[0].asarray(), parse_tiff_description(tif.pages[0].description)
    assert not metadata['result']['incomplete'] and metadata['result']['n_used'] == 12
    # Blank levels are fitted to the completed stack, so nothing reaches past white.
    assert metadata['mapping']['white'] == pytest.approx(win.white.value()) and np.nanmax(image) < 1
    # The same suggestion again never replaces the first result.
    prompts.files = [None]
    run()
    assert len(images(out)) == 2 and not prompts.questions


def test_cancelling_the_prompt_starts_nothing(stack, monkeypatch):
    app, win, out, prompts, run = stack
    monkeypatch.setattr(win, '_run', lambda: pytest.fail('stacked without a destination'))
    prompts.files = ['']
    win._stack()
    assert 'Stack not started' in win.status.text() and win.stack_output is None
    assert win.stack_btn.isEnabled() and win.encoding.isEnabled() and not images(out)


def test_existing_file_is_replaced_only_with_consent_and_only_by_a_completed_stack(stack):
    app, win, out, prompts, run = stack
    taken, other = out / 'mine.tif', out / 'other.tif'
    for path in (taken, other):
        path.write_bytes(b'old image')
    # Declining asks for another location; agreeing uses that exact file.
    prompts.files, prompts.replace = [taken, other], [False, True]
    win._stack()
    assert prompts.questions == [f'Replace {taken}?', f'Replace {other}?']
    assert prompts.asked[1][1] == str(taken)
    assert other.read_bytes() == b'old image'  # Kept until the stack completes.
    assert not win.encoding.isEnabled() and not win.save_coverage.isEnabled()
    pump(app, lambda: win.job is None and win.run_stage is None and win.export_worker is None, timeout=30)
    assert taken.read_bytes() == b'old image' and images(out) == [taken, other]
    assert tifffile.imread(other).shape == (48, 48)
    assert win.encoding.isEnabled()


def test_agreeing_to_replace_the_suggested_name_uses_it_exactly(stack):
    app, win, out, prompts, run = stack
    suggested = out / 'Jup-planetrecon.tif'
    suggested.write_bytes(b'old image')
    prompts.files, prompts.replace = [None], [True]
    run()
    assert images(out) == [suggested] and tifffile.imread(suggested).shape == (48, 48)


def test_unusable_destinations_are_refused_before_stacking(stack):
    app, win, out, prompts, run = stack
    win.encoding.setCurrentText('png16')
    prompts.files = [out / 'missing' / 'a.png', out / 'a.tif', win.path, out / 'chosen']
    run()
    assert len(prompts.warnings) == 3 and 'not an existing folder' in prompts.warnings[0]
    assert all('requires suffix .png' in text for text in prompts.warnings[1:])
    assert images(out) == [out / 'chosen.png'] and not prompts.questions
    assert win.last_directory == str(out)


def test_check_destination(tmp_path):
    check_destination(tmp_path / 'a.TIFF', 'tiff32')
    (tmp_path / 'folder.tif').mkdir()
    with pytest.raises(IsADirectoryError):
        check_destination(tmp_path / 'folder.tif', 'tiff32')
    locked = tmp_path / 'locked'
    locked.mkdir(mode=0o500)
    if os.geteuid():  # Root may write anywhere.
        with pytest.raises(PermissionError):
            check_destination(locked / 'a.tif', 'tiff16')


@pytest.mark.parametrize('elsewhere', [True, False])
def test_failed_save_asks_for_another_location(stack, monkeypatch, elsewhere):
    import planetrecon.gui.app as module
    app, win, out, prompts, run = stack
    export = module.export_result

    def full(result, path, *args, **kwargs):
        if path.name == 'full.tif':
            raise OSError('No space left on device')
        return export(result, path, *args, **kwargs)
    monkeypatch.setattr(module, 'export_result', full)
    prompts.files = [out / 'full.tif', out / 'free.tif' if elsewhere else '']
    run()
    pump(app, lambda: len(prompts.asked) == 2 and win.export_worker is None)
    assert prompts.asked[1] == ('Save failed: choose where to save the stacked image', str(out / 'full.tif'))
    assert images(out) == ([out / 'free.tif'] if elsewhere else [])
    assert ('Saved' if elsewhere else 'The stack was not saved') in win.save_status.text()
    if not elsewhere:
        assert 'No space left' in win.save_status.text()


def test_file_created_while_stacking_is_not_replaced(stack):
    app, win, out, prompts, run = stack
    late = out / 'late.tif'
    prompts.files = [late, out / 'second.tif']
    win._stack()
    late.write_bytes(b'someone else')
    pump(app, lambda: len(prompts.asked) == 2 and win.export_worker is None and not win.stack_saving, timeout=30)
    assert late.read_bytes() == b'someone else' and images(out) == [late, out / 'second.tif']


def test_cancelled_stack_is_not_saved(stack):
    app, win, out, prompts, run = stack
    target = out / 'keep.tif'
    target.write_bytes(b'old image')
    prompts.files, prompts.replace = [target], [True]
    win._stack()
    win._cancel()
    pump(app, lambda: win.job is None, timeout=30)
    assert win.stack_output is None and win.export_worker is None
    assert target.read_bytes() == b'old image'
    assert 'Nothing was saved' in win.save_status.text() and win.encoding.isEnabled()


def test_a_run_without_its_own_result_never_saves_the_previous_one(stack):
    app, win, out, prompts, run = stack
    win._accept_result(result_payload(result(incomplete=False)))
    previous = win.last_result
    win.stack_output, win.stack_received = (out / 'new.tif', False, False), False
    win._processing_done('completed')
    assert win.last_result is previous and win.export_worker is None and not images(out)
    for payload, kind in ((result(incomplete=True), 'completed'), (result(incomplete=False), 'error')):
        win.stack_output = (out / 'new.tif', False, False)
        win._accept_result(result_payload(payload))
        win._processing_done(kind)
        assert win.stack_output is None and win.export_worker is None and not images(out)


def test_export_settings_are_checked_before_asking_and_never_lose_the_stack(stack):
    app, win, out, prompts, run = stack
    for black, white in (('not-a-number', ''), ('200', '100'), ('inf', '')):
        win.save_black.setText(black)
        win.save_white.setText(white)
        win._stack()
        assert win.error.text() and not prompts.asked and win.job is None
    # A level typed alone is judged against the finished stack, which is still saved.
    win.save_black.setText('1e9')
    win.save_white.clear()
    prompts.files = [out / 'levels.tif']
    run()
    assert 'Saved with the display levels instead' in win.error.text()
    with tifffile.TiffFile(out / 'levels.tif') as tif:
        mapping = parse_tiff_description(tif.pages[0].description)['mapping']
    assert mapping['black'] == pytest.approx(win.black.value()) and mapping['white'] == pytest.approx(win.white.value())
    assert win.save_black.text() == '1e9'
    win.save_black.clear()
    assert isinstance(win._export_config(), ExportConfig)
