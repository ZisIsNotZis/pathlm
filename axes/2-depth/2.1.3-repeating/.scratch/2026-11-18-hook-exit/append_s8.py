import hashlib, subprocess, sys

P = r'D:/vibe/pathlm/axes/2-depth/2.1.3-repeating/RESEARCH.md'
NL = chr(10)

b = open(P, 'rb').read()
t = b.decode('utf-8')
print('BEFORE', len(b), hashlib.sha256(b).hexdigest(), 'nl', b.count(bytes([10])), 'crlf', b.count(bytes([13, 10])))
assert t.count('## 8 ') == 0, 'S8 already present'
assert b.endswith(bytes([10])) and not b.endswith(bytes([10, 10])), 'tail shape unexpected'

add = (
    NL +
    '## 8 上层裁决回报（append-only，2026-11-18T11:06Z）' + NL + NL +
    '本节只登记上层已经作出的裁决，用于取代 §7 末尾那条「仍待定」的表述；'
    '**§7 正文与其中所有读数、§4/§6 表格均不改动，本文件既有字节一个不变**' +
    '（本节为纯追加，追加前后前缀逐字节相同）。' + NL + NL +
    '1. **§6 L89 / L107 执行者身份叙述：不统一、不改写正文。** 上层裁决为保持 §6 原样，'
    '下游一律以 §7 的中立口径为准 —— 产物自带 `not_human_acceptance=true` / `quality_claim=false`，'
    '实际执行者以原始产物与运行日志记录字段为准，本文件与下游均不写「用户亲跑」「Codex 执行」这类归属表述。' + NL +
    '2. **项目级最终验收已收并接受**：`review-fourarm-cloze-v3/PROJECT-ACCEPTANCE.md`（判词：在'
    '「代表系统＋判别证据＋明确边界」意义上收口通过、无阻塞缺口、不是真人验收）；其链接已由上层接回 `docs/plan.md` L27。' + NL +
    '3. **「每例双深度取法」是否升格协议层新 prereg：本阶段不新开。** 本阶段以已执行并复核的'
    '`index_order` 对照作为有界代表；该取法留待下一轮扩大样本、辨别路由收益时**另行预登记**'
    '（届时才改 `PROTOCOL-gpu.md` 并新增契约与绑定时序）。⇒ §7 末条「仍待定」由本条取代，'
    '本阶段不再是待决项，也无需真人即时裁决。' + NL + NL +
    '**本文件仍未改动 `PROTOCOL-gpu.md` 任何字节**，也未据此认定为预登记结论；§7 四例'
    '`NLL(d4)−NLL(d3)` 全负仍是事后逐例折算、n=4、非预登记统计量。' + NL + NL +
    '— 本节同样标注：**不是真人验收。**' + NL
)

out = (t + add).encode('utf-8')
open(P, 'wb').write(out)
b2 = open(P, 'rb').read()
print('AFTER', len(b2), hashlib.sha256(b2).hexdigest(), 'nl', b2.count(bytes([10])), 'crlf', b2.count(bytes([13, 10])))
print('PREFIX_SAME', b2[:len(b)] == b)
print('S8_count', b2.decode('utf-8').count('## 8 '))

R = 'D:/vibe/pathlm'
PY = R + '/.scratch/2026-11-13-gpu-resume/venv310-cu128/Scripts/python.exe'
r = subprocess.run([PY, '-B', '-X', 'utf8', R + '/tools/check_docs.py', '--check'],
                   capture_output=True, text=True, encoding='utf-8', errors='replace', cwd=R)
print('check_docs rc', r.returncode)
for l in (r.stdout or '').split(chr(10)):
    if l.startswith('扫描') or ('→' in l and '（' in l):
        print('|', l[:240])
print('RESEARCH_HITS', sum(1 for l in (r.stdout or '').split(chr(10)) if '2.1.3-repeating/RESEARCH.md' in l))
