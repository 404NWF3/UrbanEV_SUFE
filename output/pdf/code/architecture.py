"""Model diagram with live SVG text. Render with /usr/bin/python3."""
from pathlib import Path
from playwright.sync_api import sync_playwright
import subprocess,sys
base=Path(__file__).resolve().parents[1]
out=base/'figures'/'figmodel'
qa=base/'qa'
scripts=base.parents[1]/'.agents/skills/nature-figure/scripts'
ink='#192F46'; navy='#3C556D'; tree='#A45C20'; blue='#31669B'; green='#007B72'
sky='#D8E9F7'; ice='#F2F7FC'; sand='#FFF5E7'; honey='#F3C887'
svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="464pt" height="260pt" viewBox="0 0 464 260" font-family="Arial Unicode MS" fill="{ink}"><title>树与序列融合模型的预测流程与训练目标</title><rect width="464" height="260" fill="white"/>']
put=svg.append
def group(name):put(f'<g id="{name}">')
def end():put('</g>')
def box(x,y,w,h,f='white',s='none',r=2,lw=.65):
 put(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{f}" stroke="{s}" stroke-width="{lw}"/>')
def text(x,y,t,z=8,a='middle',c=ink):
 put(f'<text x="{x}" y="{y}" font-size="{z}" text-anchor="{a}" fill="{c}">{t}</text>')
def path(d,c=navy,w=.9):
 put(f'<path d="{d}" stroke="{c}" stroke-width="{w}" fill="none" stroke-linejoin="round" stroke-linecap="round"/>')
def dot(x,y,r,c,s='none',lw=.7):put(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}" stroke="{s}" stroke-width="{lw}"/>')
def arrow(name,x,y,X,Y=None,mid=None,c=navy):
 group('e-'+name)
 Y=y if Y is None else Y
 bend='' if Y==y else f'H{mid} V{Y}'
 path(f'M{x} {y} {bend} H{X-3.6}',c,1.05)
 put(f'<path d="M{X-4.3} {Y-2.2}l4.3 2.2 -4.3 2.2Z" fill="{c}"/>')
 end()
def badge(x,y,t):
 if t=='S': dot(x,y,5.35,ink)
 else: box(x-5.35,y-5.35,10.7,10.7,green,r=1.4)
 text(x,y+2.55,t,7.3,c='white')
def weight(x,y):
 dot(x,y,9,'white',blue,1.2)
 text(x,y+3.05,'Σ',9,c=blue)
def net(x,y):
 for v in [-7,0,7]:
  for w in [-9,-3,3,9]:
   path(f'M{x} {y+v} L{x+15} {y+w}',blue,.48)
   path(f'M{x+15} {y+w} L{x+30} {y+v}',blue,.48)
 for dx,ys in [(0,[-7,0,7]),(15,[-9,-3,3,9]),(30,[-7,0,7])]:
  for dy in ys:dot(x+dx,y+dy,2.1,'white' if dx!=15 else blue,blue)
def tree_icon(x,y,flip):
 for i in (-1,1):
  path(f'M{x} {y-8} L{x+i*6} {y}',tree)
  if i==flip:
   for j in (-1,1):
    path(f'M{x+i*6} {y} l{j*4} 8',tree)
    box(x+i*6+j*4-1.9,y+6.1,3.8,3.8,honey,tree,.45)
  dot(x+i*6,y,2.1,'white',tree)
 dot(x,y-8,2.4,tree)
def percentile(key,y,c):
 group('n-'+key+'-percentile')
 path(f'M309 {y-13} V{y+9} H340',navy,.7)
 path(f'M310 {y+7} h5 v-2 h4 v-4 h4 v-6 h6 v-4 h4 v-3 h6',c,1.45)
 dot(327,y-5,2.25,c,'white')
 text(325,y+20,'验证集百分位',7.2)
 end()
group('c-streams')
box(1,2,291,49,sand,'#EACCAA',5)
box(1,58,291,142,ice,'#BDD3E8',5)
for y in [105,153]:path(f'M8 {y} H222','#D1E0EE',.55)
end()
group('n-features')
for i in range(5):
 for j in range(4):
  box(10+5*i,16+5*j,4.2,4.2,[honey,'#F9DFB6',tree,'#E9AE64','white'][(i+2*j)%5],r=.45)
text(44,24,'81 项特征',8.8,'start');text(44,35,'统计、负荷与价格',7.2,'start')
end()
group('n-history')
path('M9 69 V91 H36',navy,.65)
path('M10 86 L13 81 L15 85 L18 78 L21 83 L23 82 L26 75 L28 79 L32 77 L35 69',blue,1.4)
text(44,79,'历史不可用率',8.8,'start');text(44,90,'过去 168 小时',7.2,'start')
end()
group('n-time')
box(10,119,24,21,'white',blue,2,1);box(10,119,24,6,blue,r=1.4)
for x in (16,28):path(f'M{x} 117 v5',blue,1.8)
for x in (15,20,25,30):
 for y in (129,135):dot(x,y,1.3,blue if x!=25 else 'white',blue)
text(44,127,'时间特征',8.8,'start');text(44,138,'小时、星期与周末',7.2,'start')
end()
group('n-prior')
for i,h in enumerate([7,13,9,17,21]):box(10+5*i,188-h,3.7,h,blue if i%2==0 else '#8AB7DA',r=.5)
path('M9 189 H36',navy,.65)
text(44,175,'历史统计',8.8,'start');text(44,186,'越线与充电行为',7.2,'start')
end()
for key,y in [('tree',26),('local',81),('time',129),('prior',177)]:arrow(key+'-input',106,y,119,c=tree if y==26 else blue)
group('n-lightgbm')
for x,i in [(135,1),(161,-1),(187,1)]:tree_icon(x,23,i)
text(161,45,'LightGBM',8.8)
end()
group('n-transformer')
for i in range(7):
 for j in range(4):
  box(123+i*4.4,67+4.1*j,3.55,3.6,[blue,'#8AB7DA','#C2DBEF'][(i+j*j)%3],r=.4)
arrow('embedding',157,75,170,c=blue)
for i in range(7):
 for j in range(7):box(174+2.65*i,66+2.65*j,2.3,2.3,blue if i==j else ('#8AB7DA' if (i+2*j)%5==0 else '#C1DBF0'),r=.15)
text(138,96,'7 × 24 h',7.2);text(183,96,'Transformer',8)
end()
for y,key,label in [(129,'time','时间周期'),(177,'prior','历史先验')]:
 group('n-mlp-'+key);net(127,y);text(181,y-1,'MLP',8.8);text(181,y+10,label,7.2);end()
group('n-tree-output')
arrow('tree-score',203,26,228,c=tree);text(257,29,'高占用概率');badge(257,14,'S')
end()
for key,y,tag in [('local',81,'S'),('time',129,'E'),('prior',177,'E')]:
 badge(216,y-10,tag)
 if y==129:arrow(key+'-logit',203,y,253,c=blue)
 else:
  group('e-'+key+'-logit')
  sign=1 if y<129 else -1
  tip=129-sign*9.5
  path(f'M203 {y} H262 V{tip-4*sign}',blue,1.05)
  put(f'<path d="M262 {tip} l-2.2 {-4.3*sign} h4.4Z" fill="{blue}"/>')
  end()
group('n-neural-output')
weight(262,129);badge(280,119,'S')
end()
arrow('tree-reference',281,26,305,c=tree)
arrow('neural-reference',271,129,305,c=blue)
percentile('tree',26,tree);percentile('neural',129,blue)
arrow('tree-weight',344,26,383,71,371,tree)
arrow('neural-weight',344,129,383,83,371,blue)
text(356,20,'0.70',8.8,c=tree);text(356,123,'0.30',8.8,c=blue)
group('n-fusion')
dot(392,77,11,green);text(392,80,'Σ',9,c='white');text(392,101,'加权融合',8)
end()
arrow('ranking',403,77,423,c=green)
group('n-ranking')
for i,w in enumerate([29,22,16,9]):
 box(427,65+7*i,w,4.5,[green,'#449C97','#78B8B2','#AECDC9'][i],r=.9)
text(442,101,'风险排序')
end()
group('c-legend')
path('M305 161 H461','#B8C9D2',.65)
badge(312,174,'S');text(323,177,'高占用',8,'start')
badge(383,174,'E');text(394,177,'首次越线',8,'start')
dot(312,191,5.4,'white',blue);text(312,193.5,'Σ',7.2,c=blue)
text(323,194,'可学习权重',7.2,'start')
dot(383,191,5.4,green);text(383,193.5,'Σ',7.2,c='white')
text(394,194,'固定权重',7.2,'start')
end()
group('c-losses')
path('M2 211 H462','#AABFCD',.7)
text(5,227,'LightGBM',8.8,'start');text(5,244,'二元交叉熵',8,'start')
path('M64 219 V253','#B6CAD6',.65)
text(77,228,'神经网络损失 =',8,'start')

for x,t,desc in [(159,'主损失','综合得分的加权交叉熵'),(270,'分支损失之和','各分支的加权交叉熵'),(399,'排序损失','同小时排序（ListNet）')]:
 text(x,228,t,8.8);text(x,245,desc,7.2)
text(207,228,'+  0.3 ×',8.8);text(337,228,'+  0.2 ×',8.8)
end()
put('</svg>')
out.with_suffix('.svg').write_text('\n'.join(svg))
audit=subprocess.run([sys.executable,str(scripts/'audit_svg_schematic.py'),str(out.with_suffix('.svg')),'--max-pt','9.1'],capture_output=True,text=True)
print(audit.stdout,audit.stderr);(qa/'figmodel.svg-audit.txt').write_text(audit.stdout);audit.check_returncode()
with sync_playwright() as p:
 b=p.chromium.launch()
 page=b.new_page(viewport={'width':620,'height':347})
 page.set_content('<style>@page{size:464pt 260pt;margin:0}body{margin:0}svg{display:block}</style>'+'\n'.join(svg))
 page.evaluate('document.fonts.ready')
 page.pdf(path=str(out.with_suffix('.pdf')),print_background=True,prefer_css_page_size=True)
 b.close()
subprocess.run(['pdftocairo','-png','-singlefile','-r','600',str(out.with_suffix('.pdf')),str(out)],check=True)
