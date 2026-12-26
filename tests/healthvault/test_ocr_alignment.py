"""Regression contracts for table blanks, incompatible rows and measurement spans."""
import unittest

from healthvault.ocr.unit_review import propose_units
from healthvault.web.evidence import layout_blocks
from healthvault.web.extraction import build_natural_preview


def box(text, x, y, page=1, scale=1):
    return dict(text=text, page=page, polygon=[[a*scale,b*scale] for a,b in
                ((x,y),(x+40,y),(x+40,y+12),(x,y+12))])


def preview(blocks):
    text, blocks = layout_blocks(blocks)
    return build_natural_preview('image', text, {}, blocks=blocks, original_text=text)


class Alignment(unittest.TestCase):
    def test_blank_cell_cannot_read_the_reference_column_or_watermark(self):
        blocks = [box('项目 结果',0,0)]
        for index, code in enumerate(('RBC','MCV','HGB'),1):
            blocks.extend([box(code,0,20*index), box('6',50,20*index), box('1--7',125,20*index)])
        for text in ('555', '555文字', '22～45', '22–45'):
            result=preview(blocks+[box('P-LCR',0,80),box(text,125,80)])
            self.assertEqual(len(result['review_rows']),3)
            self.assertFalse(result['indicators'])
            self.assertTrue(all(r['reference_range']['upper']==7 and r['flag']=='unknown'
                                for r in result['review_rows']))

    def test_uncertain_abbreviations_stay_out_of_confirmed_series(self):
        raw = ("项目 结果\nPLT & 123 10Λ9/L\nPLT-I 124 10^9/L\nMPV 9 fL\nPOW 8 - fL\n"
               "红细胞分布宽度-CV [RDW-18.5 11.0--15.0\n红细胞分布宽度-SD [RDW-!--- 34--52")
        p=build_natural_preview('table',raw,{})
        self.assertEqual(['mpv'],[r['code'] for r in p['indicators']])
        self.assertEqual([123,8,18.5],[r['value'] for r in p['review_rows']])
        self.assertEqual(['POW','RDW-'],[r['editor']['observed_abbr'] for r in p['review_rows'][1:]])
        self.assertEqual('10Λ9/L',p['review_rows'][0]['editor']['unread_unit'])

    def test_unit_recheck_needs_same_value_label_and_position(self):
        def cells(value,unit,scale=1,x=120):
            text,blocks=layout_blocks([box('Item Data Unit',0,0,scale=scale),box('RBC',0,20,scale=scale),
                box(value,60,20,scale=scale),box(unit,x,20,scale=scale),
                box('HCT 39 %',0,40,scale=scale),box('MCV 87 fL',0,60,scale=scale)])
            return dict(text=text,blocks=blocks)
        first=cells('4.01','10A12/L')
        self.assertEqual(0,propose_units(first,cells('4.02','10^12/L',3),3))
        self.assertEqual(0,propose_units(first,cells('4.01','10^12/L',3,210),3))
        self.assertEqual(1,propose_units(first,cells('4.01','10^12/L',3),3))
        p=preview(first['blocks'])
        self.assertEqual('10^12/L',p['review_rows'][0]['unit_suggestion'])
        self.assertEqual('',p['review_rows'][0]['unit'])
        self.assertIn('10A12/L',first['text'])

    def test_only_broken_measurements_can_join_and_both_regions_remain(self):
        for a,b in [('双侧颈动脉及左侧颈内动脉可见斑块，较','大范围约8×2mm'),
                    ('双侧颈动脉可见斑块，范围约8','×2mm')]:
            item=preview([box(a,5,0),box(b,5,15)])['imaging_findings'][0]
            self.assertEqual('unspecified',item['laterality'])
            self.assertIn('双侧',item['body_site'])
            self.assertEqual([8,2],item['dimensions_mm'])
            self.assertEqual(2,len(item['evidence']['regions']))
            for other in (box(b,5,15,page=2),box(b,220,15),box(b,5,70)):
                self.assertFalse(preview([box(a,5,0),other])['imaging_findings'][0]['dimensions_mm'])
        neg=preview([box('右侧颈动脉未见斑块，较',2,0),box('大范围约8×2mm',2,16)])
        self.assertEqual('未见',neg['imaging_findings'][0]['state'])
        self.assertEqual([],neg['imaging_findings'][0]['dimensions_mm'])

    def test_panels_and_column_identifiers(self):
        blocks=[box('超声所见：',0,0),box('超声特征：',200,0),
                box('左侧甲状腺结节',0,20),box('双侧未见结节',200,20),
                box('检查日期：2025-01-01',0,40)]
        p=preview(blocks)
        self.assertFalse(p['can_confirm'])
        self.assertIn('multiple_report_panels',[e['code'] for e in p['issues']])
        _,out=layout_blocks([box('WBC 7',0,1),box('HGB 90',250,1)])
        self.assertEqual(2,len({b['block_id'] for b in out}))
