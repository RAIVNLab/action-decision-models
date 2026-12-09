"""Package sanitized gallery SVGs as local, interactive DOM markup (no fetch required)."""
from pathlib import Path
import xml.etree.ElementTree as ET
import json, re, hashlib
ROOT=Path(__file__).resolve().parents[1]
NS='http://www.w3.org/2000/svg'
XLINK='http://www.w3.org/1999/xlink'
ET.register_namespace('',NS);ET.register_namespace('xlink',XLINK)
q=lambda tag:'{'+NS+'}'+tag
CONFIG={
 'overview':dict(title='Figure 1 · One decision model, three uses',views=[['all','Complete overview',[0,0,504,279.36]]],note='Privileged future observations train the teacher’s preferences. The deployed ADM compares actions using present context. The three application panels show reported results; the top preference bars are schematic.'),
 'api-scaling':dict(title='Select better actions. Extend the API frontier.',views=[['all','All panels + legend',[0,0,633.6,176.050526]],['cost','API cost',[0,0,173,176.050526]],['steps','Browser steps',[166,0,138,176.050526]],['latency','Task latency',[300,0,140,176.050526]]],note='Mean valid-only success from the original API study; API cost uses a logarithmic axis. Purple is best-of-N decision scaling, gray/green is single-call scaling. Configurations and costs are historical.'),
 'lookahead-supervision':dict(title='Lookahead improves teacher and student decisions.',views=[['all','Teacher + student',[0,0,252,162]],['teacher','Teacher decisions',[0,0,130,142]],['student','Deployed students',[145,0,107,142]]],note='Original held-out rollout and student-online gains with unchanged 95% intervals. Students use approximately 1.4k subset states. H=4 improves the observed student gain to +2.2 pp; longer horizons are not monotonically better.'),
 'head-size':dict(title='Lookahead helps every tested head size.',views=[['all','Success + paired benefit',[0,0,252,162]],['success','Gains over actor',[0,0,130,142]],['benefit','Lookahead benefit',[134,0,118,142]]],note='Three runs per condition; contemporaneous SFT controls. Paired lookahead gains: +5.7 pp (4M), +4.4 pp (23M), +2.7 pp (1.8B). Original confidence intervals, not estimates from pixels.'),
 'efficiency':dict(title='The complete success–cost frontier.',views=[['all','All panels + legend',[0,0,563.071,102.7552]],['params','System parameters',[0,0,162,102.7552]],['compute','Inference compute',[157,0,150,102.7552]],['latency','Task latency',[307,0,147,102.7552]]],note='Original gallery vector, with observed frontier and all configurations preserved. Three-benchmark mean overall success. Costs and success can come from different cohorts; comparison does not isolate architecture.'),
 'rl-learning':dict(title='Higher success. Fewer repeated actions.',views=[['all','All four panels',[0,0,518.4,147.6]],['reward','Training rewards',[0,0,129,129]],['success','Validation success',[129,0,143,129]],['outcomes','Success vs. repetition',[270,0,127,129]],['repetition','Repetition thresholds',[396,0,122.4,129]]],note='Local-browser protocol with GPT-4.1 judge; aborted tasks excluded. Original 95% task-bootstrap intervals. Repetition intervals are pointwise. Purple: ADM bonus; dark gray: 56-group outcome control; light gray: 48-group control.'),
 'architecture':dict(title='Two routes to action preferences.',views=[['all','All architectures',[0,0,241.2,140.4]],['head','Compact heads',[0,17,152,123.4]],['decoder','Adapted decoder',[151,17,90.2,123.4]]],note='Compact heads reuse frozen actor features; the decoder adapts frozen weights with LoRA. Joint and independent attention are shown in purple. Select a branch to expand it.'),
 'offline-gains':dict(title='Preference distillation improves the actor.',views=[['all','Mean gain + uncertainty',[0,0,198.16125,103.544]]],note='Gallery’s standalone Table 7 gain plot, with reported paired 95% intervals. Gains are calculated before rounding (Teacher SFT +0.1, Filtered SFT −1.4), so they can differ from subtracting the rounded table means. RPO gains +5.7 pp.')
}
COLORS={'#9575ee':'ADM / lookahead benefit','#8246e5':'ADM','#8c55e7':'Best-of-N ADM','#9867ea':'Best-of-N ADM','#654fa1':'ADM','#ed8b74':'Lookahead H=4','#f4b4a4':'Lookahead H=1','#c8644c':'Lookahead H=6','#edb774':'Oracle','#489379':'Sol single-call scaling','#687580':'Luna single-call scaling','#b0aeb7':'Outcome only · 48 groups','#7c7887':'Reference / control','#b69ae8':'ADM','#d9cbf7':'ADM','#b65cb8':'ADM-distilled actor'}
PACK={}
for name,cfg in CONFIG.items():
 p=ROOT/'dist/assets/vector'/f'{name}.svg'
 root=ET.fromstring(p.read_text())
 # Treat upstream SVG as data, never active content. Local embedded raster screenshots are allowed.
 for parent in root.iter():
  for child in list(parent):
   if child.tag in [q('metadata'),q('script'),q('foreignObject'),q('style')]:parent.remove(child)
  for attr in list(parent.attrib):
   if attr.lower().startswith('on'):del parent.attrib[attr]
   if attr in ['href','{'+XLINK+'}href']:
    value=parent.attrib[attr]
    if not (value.startswith('#') or value.startswith('data:image/png;base64,') or value.startswith('data:image/jpeg;base64,')):raise ValueError(f'Unexpected SVG resource: {value[:80]}')
 ids={el.attrib['id']:f'{name}--{el.attrib["id"]}' for el in root.iter() if 'id' in el.attrib}
 for el in root.iter():
  for attr,value in list(el.attrib.items()):
   if attr=='id':el.set(attr,ids[value]);continue
   value=re.sub(r'url\(#([^)]*)\)',lambda m:'url(#'+ids[m[1]]+')',value)
   if attr in ['href','{'+XLINK+'}href'] and value.startswith('#'):value='#'+ids[value[1:]]
   value=value.replace("'Albert Sans'","Albert").replace('"Albert Sans"','Albert')
   el.set(attr,value)
 root.attrib.pop('width',None);root.attrib.pop('height',None)
 root.set('class','native-figure');root.set('role','group');root.set('aria-label',cfg['title'])
 axes=[el for el in root.iter(q('g')) if re.search(r'--axes_\d+$',el.get('id',''))]
 datum_count=0
 for index,axis in enumerate(axes):
  axis.set('class','vector-panel');axis.set('style',f'--panel-order:{index}')
  groups=[]
  for child in axis:
   ident=child.get('id','')
   if re.search(r'--(?:PathCollection|LineCollection|line2d)_',ident):groups.append(child)
   elif name in ['overview','architecture'] and re.search(r'--(?:patch|text|image)_',ident):groups.append(child)
  for j,g in enumerate(groups):
   raw=ET.tostring(g,encoding='unicode')
   colors=set(re.findall(r'#[a-fA-F0-9]{6}',raw))
   label=next((COLORS[c] for c in COLORS if c in colors),'Reported curve / interval')
   if name=='rl-learning' and '#7c7887' in colors:label='Outcome only · 56 groups'
   if name=='lookahead-supervision' and colors=={'#7c7887','#ffffff'}:label='Pre-execution teacher'
   if name=='head-size' and '#ed8b74' in colors:label='Lookahead H=4'
   if name=='api-scaling' and 'PathCollection_' in ident:
    labels=['Sol high · ≤30 steps','Luna baseline','Luna · 0.5× max tokens','Luna · 2× max tokens','Luna xhigh effort','Luna · ≤60 steps','Luna · ≤120 steps','Sol high · ≤60 steps','Sol high · ≤120 steps','Sol xhigh · ≤30 steps','ADM N=3 · ≤30 steps','ADM N=5 · ≤30 steps','ADM N=2 · ≤30 steps','Luna ADM N=5 · ≤60 steps','Cached ADM N=3 · ≤30 steps','Cached ADM N=5 · ≤60 steps']
    label=labels[(int(ident.rsplit('_',1)[1])-1)%16]
   if name=='lookahead-supervision' and re.search(r'--line2d_(22|23|24|25|26|48|49|50|51|52)$',ident):
    number=int(ident.rsplit('_',1)[1]);position=number-(22 if number<27 else 48)
    values=[1.6,2.7,3.2,3.2,3.5] if number<27 else [-1.3,1.4,2.2,1.3,2.0]
    label=('Teacher' if number<27 else 'Student')+' · '+['Pre-execution','H=1','H=4','H=6','Oracle'][position]+f' · {values[position]:+g} pp gain'
   if name=='head-size' and re.search(r'--line2d_(21|22|23|24|25|26|42|43|44)$',ident):
    number=int(ident.rsplit('_',1)[1])
    if number<27:
     i=number-21;label=['4M','23M','1.8B'][i//2]+' · '+('Pre-execution' if i%2==0 else 'Lookahead H=4')+f' · {[5.0,10.7,3.3,7.7,4.9,7.6][i]:+g} pp vs. actor'
    else:label=['4M','23M','1.8B'][number-42]+f' · {[5.7,4.4,2.7][number-42]:+g} pp lookahead benefit'
   family='adm' if any(c in colors for c in ['#9575ee','#8246e5','#8c55e7','#9867ea','#654fa1','#b69ae8','#d9cbf7','#b65cb8']) else ('lookahead' if any(c in colors for c in ['#ed8b74','#f4b4a4','#c8644c','#edb774']) else 'reference')
   g.set('class','vector-datum');g.set('data-family',family);g.set('style',f'--datum-delay:{min(index*300+j*75,1800)}ms')
   g.set('data-label',label)
   if name not in ['overview','architecture']:
    title=ET.Element(q('title'));title.text=label;g.insert(0,title)
    g.set('tabindex','0');g.set('role','button');g.set('aria-label',label+'; focus to highlight this trace');g.set('aria-pressed','false')
   datum_count+=1
 # Preserve the PDF-converted artwork once, revealing disjoint clipped regions.
 if name=='overview':
  artwork=ET.Element(q('g'),{'id':'overview--artwork'})
  for child in list(root):
   root.remove(child);artwork.append(child)
  defs=ET.SubElement(root,q('defs'));defs.append(artwork)
  # These original PDF groups contain the two header bands and the complete
  # lavender frame. Paint them once at full opacity beneath animated contents.
  frame=ET.SubElement(root,q('g'),{'class':'overview-frame','data-static':'overview-frame'})
  structural=list(artwork)[2:6]
  assert len(structural)==4 and all(el.tag==q('g') for el in structural)
  for i,part in enumerate(structural):
   part.set('id',f'overview--structural-{i}')
   ET.SubElement(frame,q('use'),{'{'+XLINK+'}href':f'#overview--structural-{i}'})
  # Build the full top row first. Then both branches receive their inputs,
  # show their models, and produce their outputs in synchronized pairs.
  regions={
   'state-and-task':(0,[(0,0,180,35),(0,35,69,120)]),
   'candidate-actions':(1350,[(69,35,41,120)]),
   'privileged-lookahead':(2700,[(110,35,70,120)]),
   'adm-inputs':(4050,[(0,155,85,17)]),
   'teacher-inputs':(4050,[(85,155,95,17)]),
   'adm-model':(4500,[(0,172,85,38)]),
   'teacher-model':(4500,[(85,172,95,38)]),
   'adm-and-output':(5400,[(0,210,85,69.36)]),
   'teacher-label-and-loss':(5400,[(85,210,95,69.36)]),
   'applications':(6750,[(180,0,324,279.36)])
  }
  for stage,(delay,boxes) in regions.items():
   clip_id='overview--reveal-'+stage
   clip=ET.SubElement(defs,q('clipPath'),{'id':clip_id,'clipPathUnits':'userSpaceOnUse'})
   for x,y,w,h in boxes:ET.SubElement(clip,q('rect'),{'x':str(x),'y':str(y),'width':str(w),'height':str(h)})
   group=ET.SubElement(root,q('g'),{'class':'overview-stage','data-stage':stage,'style':f'--stage-delay:{delay}ms','clip-path':f'url(#{clip_id})'})
   ET.SubElement(group,q('use'),{'{'+XLINK+'}href':'#overview--artwork'})
  datum_count=len(regions)
 # Geometry and confidence intervals remain byte-equivalent numerically; only IDs/interaction attrs change.
 PACK[name]={**cfg,'markup':ET.tostring(root,encoding='unicode'),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'marks':datum_count}
(ROOT/'dist/vectors.js').write_text('// Generated by scripts/build-vector-figures.py; sanitized original SVG geometry.\nwindow.ADM_VECTORS = '+json.dumps(PACK,ensure_ascii=False,separators=(',',':'))+';\n')
print('Packaged',len(PACK),'interactive vector figures;',sum(p['marks'] for p in PACK.values()),'animated vector groups.')
