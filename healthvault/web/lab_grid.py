"""Recover blood-count table cells without inventing missing units, ranges or dates."""
from __future__ import annotations

import re
from healthvault.domain.reports import INDICATOR_CATALOG, UNIT_ALIASES

# These abbreviations are meaningful inside CBC tables only (e.g. PCT is ambiguous elsewhere).
_CBC = {
    'WBC':'white_blood_cells','RBC':'red_blood_cells','HGB':'hemoglobin','HB':'hemoglobin',
    'HCT':'hematocrit','MCV':'mcv','MCH':'mch','MCHC':'mchc','PLT':'platelets',
    'RDW-CV':'rdw_cv','RDW-SD':'rdw_sd','MPV':'mpv','PDW':'pdw','PCT':'plateletcrit',
    'P-LCR':'large_platelet_ratio',
}
for names, root in [(('NEUT','NEU'),'neutrophil'),(('LYM','LYMPH'),'lymphocyte'),
                    (('MON','MONO'),'monocyte'),(('EOS','EO'),'eosinophil'),(('BAS','BASO'),'basophil')]:
    for name in names:
        _CBC[name+'%'] = root+'_percentage'
        _CBC[name+'#'] = root+'_count'
        _CBC[name] = root+'_count'

_LABEL = re.compile(r'(?<![A-Za-z0-9_-])('+'|'.join(map(re.escape, sorted([*_CBC,'RDW-SC','POW'],key=len,reverse=True)))+
                    r')(?![a-zA-Z0-9_#%-])|(?<=红细胞分布宽度-CV \[)(RDW-)(?=\d)', re.I)
_VALUE = re.compile(r'[\]】)）:：\s]*(\d{1,6}(?:\.\d{1,6})?)(?![.\d^/])')
_LIMITS = re.compile(r'(?<![\d.])(\d+(?:\.\d+)?)\s*(?:-{1,2}|[~～—–至])\s*(\d+(?:\.\d+)?)(?![.\d])')

def _reference_columns(blocks):
    # Reject isolated numbers in a column populated by repeated reference intervals.
    columns = {}
    for b in blocks or ():
        if b.get("polygon") and _LIMITS.fullmatch(b.get("text", "")):
            columns.setdefault(b.get("page", 1), []).append(min(p[0] for p in b["polygon"]))
    return columns


def _in_reference_column(block, columns):
    poly = block.get("polygon")
    if not poly:
        return False
    left = min(p[0] for p in poly)
    tolerance = .5 * (max(p[1] for p in poly)-min(p[1] for p in poly))
    return sum(abs(left-x) <= tolerance for x in columns.get(block.get("page", 1), [])) >= 3


def blood_table(text, blocks, original, source_id):
    """Keep exact source spans, even when a physical row was split by the layout pass."""
    if not re.search(r'(?i)(?:结果|数据|参考值|Item\s+Data)',text) or len(set(
            m[0].upper() for m in _LABEL.finditer(text))) < 3:
        return [], []
    valid, partial = [], []
    # Date corrections may add lines before or after the original table.
    offset = text.find(original) if original else 0
    ends = {b.get("span_end", -1)+offset: b for b in blocks or [] if isinstance(b.get("span_end"),int)} if offset>=0 else {}
    if offset < 0:
        # Map intact reference spans even if the opposite column on the same line changed.
        from difflib import SequenceMatcher
        by_span = {b['span_end']:b for b in blocks or [] if isinstance(b.get('span_end'),int)}
        for a,b,n in SequenceMatcher(None,original,text).get_matching_blocks():
            ends.update({end+b-a:block for end,block in by_span.items() if a<end<=a+n})
    columns = _reference_columns(blocks)
    for line_no, line in enumerate(re.finditer(r'[^\n]*\n|[^\n]+$', text),1):
        s = line[0].rstrip()
        labels = list(_LABEL.finditer(s))
        for i,m in enumerate(labels):
            name = m[0].upper()
            damaged = name in ('RDW-', 'POW')
            inferred = {'RDW-':'RDW-CV', 'POW':'PDW'}.get(name, name)
            code = _CBC.get(inferred)
            if name == 'PCT' and not re.search('血小板|PLT',text,re.I):
                continue
            spec = INDICATOR_CATALOG.get(code)
            end = labels[i+1].start() if i+1<len(labels) else len(s)
            cell = s[m.end():end]
            # Never search past a different test or a missing result placeholder.
            if name == 'PLT' and re.match(r'\s*&\s+\d', cell):
                cell = cell.replace('&', ' ', 1)
            number = _VALUE.match(cell)
            if not number:
                continue
            value = float(number[1])
            tail = cell[number.end():]
            if _in_reference_column(ends.get(line.start()+m.end()+number.end(), {}), columns):
                continue
            if re.match(r'\s*(?:\^|[AaΛ*]\s*(?:9|12)/|(?:--?|[~～—–至])\s*\d)|[\u4e00-\u9fff]', tail):
                continue
            ref = _LIMITS.search(tail)
            before = tail[:ref.start()] if ref else tail
            if name == 'POW' and (not re.search(r'\bPLT\b', text, re.I)
                                  or not re.search(r'\bMPV\b', text, re.I)
                                  or not re.match(r'[\s+\-]*fL\b', before, re.I)):
                continue
            if name == 'RDW-' and (not ref or before.strip()):
                continue
            # The arrow column may have been read as a single extra digit. Do not join it to the result.
            unit = spec.unit if spec else ''
            spellings = [unit] + [k for k,v in UNIT_ALIASES.items() if v==unit]
            pattern = r'(?<![A-Za-z0-9])(?:'+'|'.join(map(re.escape,spellings))+r')(?![A-Za-z])'
            unit_match = re.search(pattern,before,re.I) if unit else None
            if unit_match and re.fullmatch(r'[\s↑↓*+|×\-IL]*(?:1{1,2}[\s↑↓*+|×\-]*)?',before[:unit_match.start()]) is None:
                unit_match = None
            # Never cross a column of results or another test to steal its interval.
            gap = before[unit_match.end():] if unit_match else ''
            # Accept a fused arrow artefact only when the OCR rectangle itself is exactly "%1".
            fused = (unit=='%' and gap.rstrip()=='1' and
                     ends.get(line.start()+m.end()+number.end()+len(before.rstrip()),{}).get('text')=='%1')
            # A visible interval with no unit is editable but cannot determine a flag.
            pending_range = bool(ref and not unit_match and not before.strip() and not tail[ref.end():].strip())
            if ref and not pending_range and (not unit_match or not (fused or re.fullmatch(r'[\s↑↓*+|,，:：]*',gap))):
                ref = None
            edge = False
            if ref:
                end_pos = line.start()+m.end()+number.end()+ref.end()
                block = ends.get(end_pos)
                if block and block.get('page_width') and block.get('polygon'):
                    edge = max(pt[0] for pt in block['polygon']) >= block['page_width']-3
            lo,hi = (float(ref[1]),float(ref[2])) if ref else (None,None)
            if edge or (lo is not None and lo>hi):
                lo = hi = None
            span = ref.end() if ref else unit_match.end() if unit_match else 0
            quote = s[m.start():m.end()+number.end()+span].rstrip()
            details = {"source_id":source_id,"line_start":line_no,"line_end":line_no,"quote":quote}
            # Keep an exact, editable cell boundary. A trailing clipped number must
            # not become a second value or a reference interval on the next edit.
            residue = tail[span:]
            fragment = re.fullmatch(r'[\s↑↓×*+|,，:：I]*(?:fL\s*)?(?:\d+(?:\.\d*)?(?:[-~～—–]\d*)?)?\s*', residue, re.I)
            if not unit_match and name != "RDW-SC" and re.search(r"[a-zA-Z%/]", residue):
                fragment = None
            unread = re.fullmatch(r"\s*(1[08][AΛ*~^]?(?:9|12)/L|[&eB]/L|[XN])\s*", residue, re.I)
            if not unit_match and unread and spec:
                fragment = unread
            cell_text = s[m.start():end].rstrip() if fragment else quote
            editor = {"uncertain_tail": not bool(fragment), "abbr": name, "raw": cell_text, "start": line.start()+m.start(),
                      "value": number[1], "expected_unit": unit}
            item = {"editor": editor, "code":code or name,"display_name":spec.display_name if spec else "红细胞分布宽度（"+name+"）",
                    "value":value,"unit":unit if unit_match else "",
                    "reference_range":{"lower":lo,"upper":hi},"flag":"unknown","evidence":details}
            if not unit_match and unread:
                editor["unread_unit"] = unread[1]
                block = ends.get(line.start()+m.end()+number.end()+unread.end(1), {})
                if block.get("unit_suggestion") == unit and block.get("text") == unread[1]:
                    item["unit_suggestion"] = unit
                details["quote"] = cell_text
            if not unit_match or not spec or damaged:
                item["reason"] = "请核对项目缩写" if not spec else "单位未读清"
                if damaged:
                    item["reason"] = "疑似 "+inferred+"，请核对缩写"
                    editor["observed_abbr"] = name
                    editor["abbr"] = inferred
                partial.append(item)
                continue
            if lo is not None and hi is not None:
                item["flag"] = 'low' if value<lo else 'high' if value>hi else 'normal'
            else:
                item["range_note"] = "右侧可能截断" if edge or re.search(r'\d+[.-]*\s*$',tail) else "未见完整范围"
            valid.append(item)
    return valid,partial


def connect_table_labels(text, rows):
    """Associate only a unique adjacent matching name, never a value by proximity."""
    names = {
        "white_blood_cells": {"白细胞"}, "red_blood_cells": {"红细胞"},
        "mch": {"平均血红蛋白含量", "平均红细胞血红蛋白含量"},
        "mchc": {"平均血红蛋白浓度"},
    }
    covered = set()
    if not rows:
        return covered
    for n, raw in enumerate(text.splitlines(), 1):
        label = re.sub(r"\s+", "", raw)
        if re.fullmatch(r"(?:项目缩写结果单位参考(?:值|范围))+", label):
            covered.add(n)
            continue
        adjacent = [row for row in rows if row.get("editor")
                    and abs(row["evidence"]["line_start"] - n) == 1
                    and (label == row["display_name"] or label in names.get(row["code"], ()))]
        if len(adjacent) == 1 and "source_label" not in adjacent[0]:
            adjacent[0]["source_label"] = label
            covered.add(n)
    return covered
