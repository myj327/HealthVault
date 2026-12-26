"""A second local read can propose an unreadable unit. It never changes OCR text."""
from __future__ import annotations

import io
from tempfile import TemporaryDirectory


def _unit_box(blocks, editor, token):
    end = editor['start'] + len(editor['raw'])
    return next((b for b in blocks if b.get('text') == token and b.get('span_end') == end
                 and b.get('polygon')), None)


def _aligned(first, second, scale):
    for axis in (0, 1):
        a = [p[axis] for p in first['polygon']]
        b = [p[axis] / scale for p in second['polygon']]
        overlap = min(max(a),max(b)) - max(min(a),min(b))
        if overlap <= .45 * max(max(a)-min(a), max(b)-min(b)):
            return False
    return True


def propose_units(first, second, scale):
    from healthvault.web.lab_grid import blood_table
    _, pending = blood_table(first['text'], first['blocks'], first['text'], 'initial')
    valid, _ = blood_table(second['text'], second['blocks'], second['text'], 'zoom')
    count = 0
    for row in pending:
        editor = row['editor']
        if not editor.get('unread_unit'):
            continue
        original = _unit_box(first['blocks'], editor, editor['unread_unit'])
        if not original:
            continue
        matches = [r for r in valid if r['code'] == row['code']
                   and r['editor']['abbr'] == editor['abbr'] and r['editor']['value'] == editor['value']
                   and r['unit'] == editor['expected_unit']]
        if len(matches) != 1:
            continue
        match = matches[0]
        box = _unit_box(second['blocks'], match['editor'], match['unit'])
        if box and _aligned(original, box, scale):
            original['unit_suggestion'] = match['unit']
            count += 1
    return count


def magnify_if_needed(pipeline, raw, first):
    prep = first.get('preprocessing', {})
    if not prep.get('page_width') or max(prep['page_width'], prep['page_height']) > 800:
        return
    from healthvault.web.lab_grid import blood_table
    _, pending = blood_table(first['text'], first['blocks'], first['text'], 'initial')
    if not any(row['editor'].get('unread_unit') for row in pending):
        return
    from PIL import Image, ImageOps
    from healthvault.ocr.pipeline import OCRPipeline
    scale = 3
    with Image.open(io.BytesIO(raw)) as source, TemporaryDirectory() as scratch:
        image = ImageOps.exif_transpose(source)
        if max(image.size) > 800:
            return
        buffer = io.BytesIO()
        image.resize((image.width*scale, image.height*scale), Image.Resampling.LANCZOS).save(buffer, format='PNG')
        reader = OCRPipeline(scratch, engine=pipeline._get_engine())
        zoom = reader.process(buffer.getvalue(), 'zoom.png', _allow_zoom=False)
        first['unit_review'] = {'scale':scale, 'suggestions':propose_units(first, zoom, scale)}
