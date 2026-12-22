"""Keep assertion and appearance tied to the exact imaging phrase, never a diagnosis."""
import re


def traits(quote: str, *, size_verified: bool = True) -> dict[str, str]:
    term = re.search(r"结节|斑块|肌瘤|nodule|plaque|fibroid", quote, re.I)
    prefix = quote[:term.start()] if term else ""
    if re.search(r"疑|待查|待排|可能|不除外|不能排除|考虑|[?？]|不明确|uncertain|possible", quote, re.I):
        state = "待核对"
    elif (re.search(r"未见|未发现|未探及|未显示|未查及|未及|未观察到|未证实|无明确|不伴|没有|未检出|未提示|无明显|无$|未触及|\bno\b|negative for", prefix, re.I)
          or re.search(r"(?:结节|斑块|肌瘤)\s*[:：]?\s*(?:阴性|未见|未发现|未探及|未检出|未显示|[（(]-)", quote)):
        state = "未见"
    elif re.search(r"复查|病史|随访|既往|是否|排查|史$|术后|家族|建议|筛查", quote):
        state = "待核对"
    elif re.search(r"可见|发现|见|检出|存在|有|示|探及|形态|边界|回声|\d\s*(?:mm|cm|毫米|厘米)", quote, re.I):
        state = "有"
    else:
        state = "待核对"
    if not size_verified and state == "有" and re.search(r"\d\s*(?:mm|cm|毫米|厘米)",quote,re.I):
        state = "待核对"
    phrases = re.findall(r"(?:形态|形状|边缘|边界|轮廓|内部|表面|性质|呈|回声)[^，,。；;\n]{1,20}|(?:不规则|规则|椭圆形|类圆形|圆形|低回声|强回声|等回声|混合回声|磨玻璃|实性|钙化)", quote)
    return {"state": state, "shape": "，".join(dict.fromkeys(phrases)) if state != "未见" else ""}
