"""Export completed, checksum-verified matched experiments in the v9 layout."""
import argparse
import json
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from matched_v9 import file_digest

LABELS = dict(sentiment_binary='Positive / negative', sentiment_binary_familiar='Positive / negative',
              sentiment_binary_reader='Positive / negative', neutral_nonneutral='Neutral / nonneutral',
              sentiment_three_class='Three-class sentiment', reader_identity='Reader identity',
              pos='Part of speech', content_function='Content / function words',
              word_identity5='Word identity (5)', word_identity10='Word identity (10)',
              semantic_nouns='Physical / abstract nouns',
              confirmed_fixation_repetition='Same-word first / second fixation')
MODES = dict(familiar='Familiar identities', sentence='Unseen sentences', word='Unseen words',
             reader='Unseen readers', mixed='Mixed identities', occurrence_random='Random source occurrences')
HEADERS = ['Experiment','Target','Dataset / task','Experiment setup / what differs','Test setup','Averaging rule',
           'Fixed EEG','Selected EEG','Selected input / model by fold','Pre-onset','Dummy',
           'Independent non-EEG','Non-EEG benchmark details','Available trials','Number of evaluated samples',
           'Availability / coverage','Examples from saved labels','Method / interpretation']
NUMERIC_MODELS = ('ridge1','ridge100','extra_trees','pre_ridge1','dummy')
NUMERIC_NAMES = ('Ridge1','Ridge100','Extra Trees','Pre-onset','Dummy')


def table(path):
    if not path.is_file():
        return []
    try:
        return pd.read_csv(path,keep_default_na=False,dtype={'size':str}).to_dict('records')
    except pd.errors.EmptyDataError:
        return []


def data(path):
    return json.loads(path.read_text())


def label(target):
    if target in LABELS:
        return LABELS[target]
    if target.endswith('_occurrence_median'):
        return f'Occurrence-median duration ({target.split("_")[1]} ms)'
    if target.startswith('fixation_'):
        return f'Fixation duration ({target.split("_")[1]} ms)'
    return target.replace('_',' ').title()


def average(size, maximum=False):
    value = str(size)
    if value == '1':return 'Individual'
    if value == 'max40' or maximum:return 'Max40'
    return 'Exact'+value


def score(record):
    if not record or record.get('balanced_accuracy','')=='' or record.get('macro_f1','')=='':
        return None
    return f"{float(record['balanced_accuracy'])*100:.1f} / {float(record['macro_f1'])*100:.1f}"


def blocks(rows, fields):
    out = {}
    for item in rows:
        key = tuple(str(item[f]) for f in fields)
        out.setdefault(key, []).append(item)
    return out


def examples(info):
    return '\n'.join(f"{x['label']}: {', '.join(x['words'])}" for x in info.get('examples',[]))


def class_rows(root, target, dataset, start):
    info = data(root/f'targets/{target}.json')
    records = blocks(table(root/f'scores/{target}.csv'), ['mode','size'])
    choices = blocks(table(root/f'choices/{target}.csv'), ['mode','size'])
    out=[]
    for mode in info['plan']['modes']:
        for size in info['plan']['sizes']:
            key=(mode,str(size))
            by_model={r['variant']:r for r in records.get(key,[])}
            count=next((int(r['test_examples']) for r in by_model.values() if r.get('test_examples','')!=''),None)
            folds='\n'.join(f"{'①②③'[int(r['fold'])]} {r['input']} → {r['model']}"
                            for r in sorted(choices.get(key,[]),key=lambda r:r['fold']))
            first=not out
            row=[start+len(out),label(target) if first else None,dataset if first else None,
                 ('matched_v9 · contextual agent labels' if target=='semantic_nouns' else 'matched_v9') if first else None,
                 MODES[mode] if first or mode!=out[-1][0] else None,average(size),
                 score(by_model.get('fixed_eeg')),score(by_model.get('selected_eeg')),folds or None,
                 score(by_model.get('pre_control')),score(by_model.get('dummy')),None,None,
                 info['available_trials'] if first else None,count,
                 'Unavailable or incomplete three-fold coverage' if count is None else None,
                 examples(info) if first else None,None]
            out.append((mode,row,first))
    return [(row,first) for _,row,first in out]


def append_controls(rows, path, targets, dataset, index):
    records = table(path/'occurrence_controls.csv')
    missing = table(path/'occurrence_unavailable.csv')
    for target in targets:
        entries = [r for r in records if r['target']==target]
        failures = [r for r in missing if r['target']==target]
        by_condition = blocks([r for r in [*entries,*failures] if str(r.get('size','')) and r.get('mode')],
                              ['mode','size'])
        for i,((mode,size),items) in enumerate(by_condition.items()):
            models = {r.get('model'):r for r in items if score(r)}
            baseline = models.get('metadata_four',{})
            dummy = score(models.get('dummy'))
            details = '\n'.join(x for x in [
                f"{baseline['unique_occurrences']:,} source occurrences" if baseline and i==0 else '',
                f"{baseline['test_examples']:,} evaluated samples" if baseline else '',
                f'Dummy: {dummy}' if dummy else ''] if x)
            reasons = sorted({r['reason'] for r in items if r.get('reason')})
            rows.append(([index,label(target) if i==0 else None,dataset if i==0 else None,
                          'Independent occurrence control' if i==0 else None,MODES[mode],average(size),
                          None,None,None,None,None,score(baseline),details or None,None,None,
                          ' '.join(reasons) or None,None,None],i==0))
            index+=1
    return index


def earlier_sentiment(root,start):
    out=[]
    for filename,script,grouping,kind in [
        ('initial.csv','Initial averaging',['split','maximum_trials'],'initial'),
        ('spatial.csv','Spatial exact40',['size','variant'],'spatial'),
        ('sweep.csv','Broader sweep',['mode','size'],'sweep')]:
        records=table(root/filename)
        if not records:
            continue
        for i,(key,items) in enumerate(blocks(records,grouping).items()):
            row=[start+len(out),'Positive / negative' if i==0 else None,'ZuCo SR' if i==0 else None,
                 script if i==0 else None,None,None,None,None,None,None,None,None,None,None,None,None,None,None]
            if kind=='initial':
                mode,size=key
                models={(r['feature'],r['model']):r for r in items}
                row[4:7]=[MODES[mode],average(size,maximum=size=='40'),score(models.get(('post','logistic')))]
                row[9:11]=[score(models.get(('pre','logistic'))),score(models.get(('post','dummy')))]
                row[14]=(models.get(('post','logistic')) or {}).get('test_examples')
            elif kind=='spatial':
                size,variant=key
                first=items[0]
                row[3]=(script+'\n' if i==0 else '')+variant
                row[4:7]=['Unseen readers' if i==0 else None,average(size),score(first)]
                row[14]=first['test_examples']
                row[17]='Mean BA / macro-F1 across regroupings: '+score({
                    key:sum(r[key] for r in items)/len(items) for key in ('balanced_accuracy','macro_f1')})
            else:
                mode,size=key
                models={r['variant']:r for r in items}
                row[4:8]=[MODES[mode],average(size),score(models.get('fixed_reference')),score(models.get('selected_eeg'))]
                row[9:11]=[score(models.get('pre_control')),score(models.get('dummy'))]
                row[14]=(models.get('fixed_reference') or {}).get('test_examples')
            out.append((row,i==0))
    return out


def render(wb,name,headers,records,comment,widths=None):
    ws=wb.create_sheet(name)
    n=len(headers)
    for r,text in [(1,name),(3,comment)]:
        ws.cell(r,1,text)
        ws.merge_cells(start_row=r,start_column=1,end_row=r,end_column=n)
    ws['A1'].font=Font(name='Arial',size=20,bold=True,color='243B53')
    ws['A3'].font=Font(name='Arial',size=11,color='526577')
    ws['A3'].alignment=Alignment(wrap_text=True,vertical='center')
    ws.row_dimensions[3].height=34
    for c,value in enumerate(headers,1):
        cell=ws.cell(5,c,value)
        cell.font=Font(name='Arial',bold=True,color='FFFFFF')
        cell.fill=PatternFill('solid',fgColor='243B53')
        cell.alignment=Alignment(wrap_text=True,vertical='center')
        ws.column_dimensions[get_column_letter(c)].width=(widths or [20]*n)[c-1]
    ws.row_dimensions[5].height=45
    group=0
    for r,(row,start) in enumerate(records,6):
        group+=int(start)
        shade=('315C80' if group%2 else '276B68') if start else ('FFFFFF' if group%2 else 'F1F5F9')
        max_lines=1
        for c,value in enumerate(row,1):
            cell=ws.cell(r,c,value)
            if isinstance(value,str):cell.data_type='s'
            if isinstance(value,float):cell.number_format='0.000'
            if isinstance(value,int) and c!=1:cell.number_format='#,##0'
            cell.fill=PatternFill('solid',fgColor=shade)
            cell.font=Font(name='Arial',size=11,color='FFFFFF' if start else '243B53')
            cell.alignment=Alignment(wrap_text=True,vertical='center')
            width=(widths or [20]*n)[c-1]
            max_lines=max(max_lines,sum(max(1,(len(x)+width-3)//(width-2)) for x in str(value or '').split('\n')))
        ws.row_dimensions[r].height=max(45, max_lines*15+10)
    ws.freeze_panes='C6'
    ws.sheet_view.showGridLines=False
    ws.auto_filter.ref=f'A5:{get_column_letter(n)}{max(ws.max_row,5)}'


def build(root, output):
    phases={p:root/p for p in ('zuco','teco','fixations')}
    for name,path in phases.items():
        completion=data(path/'complete.json')
        if completion['status']!='completed':raise ValueError(f'{name} phase did not finish')
        for relative,sha in completion['checksums'].items():
            if file_digest(path/relative)!=sha:raise ValueError(f'{name}/{relative} checksum mismatch')
    z=phases['zuco']; t=phases['teco']; f=phases['fixations']
    specs=[
        ('Sentiment',z,['sentiment_binary_familiar','sentiment_binary_reader','neutral_nonneutral','sentiment_three_class'],'ZuCo SR'),
        ('Reader and timing',z,['reader_identity','fixation_150','fixation_200','fixation_250'],'ZuCo SR'),
        ('Language and task',z,['pos','content_function','word_identity5','word_identity10'],'ZuCo SR')]
    wb=Workbook()
    wb.remove(wb.active)
    index=1
    description=('Paired scores are BA / macro-F1 (%). Available trials precede filtering and averaging. '
                 'Evaluated samples sum the three test folds. A sample is one trial or one average. '
                 'Independent controls use one row per source word occurrence and have their own splits. '
                 'Occurrence-median duration uses at least three readers.')
    for sheet,path,names,dataset in specs:
        rows=earlier_sentiment(z,index) if sheet=='Sentiment' else []
        index+=len(rows)
        for name in names:
            new=class_rows(path,name,dataset,index)
            rows+=new
            index+=len(new)
        if sheet=='Language and task':
            reference=table(t/'zuco_sr_wordnet_reference.csv')
            for i,((mode,size),items) in enumerate(blocks(reference,['mode','size']).items()):
                model={r['variant']:r for r in items}
                fixed=model.get('fixed_eeg',{})
                rows.append(([index,label('semantic_nouns') if i==0 else None,'ZuCo SR' if i==0 else None,
                              'Existing WordNet reference' if i==0 else None,MODES[mode],average(size),
                              score(fixed),score(model.get('selected_eeg')),None,score(model.get('pre_control')),
                              score(model.get('dummy')),None,None,None,fixed.get('test_examples') or None,None,None,
                              'WordNet noun senses had to agree on an ancestor category.' if i==0 else None],i==0))
                index+=1
            new=class_rows(t,'semantic_nouns','TeCo task 1',index)
            new[0][0][-1]='Contextual agent noun labels. Historical ZuCo SR noun results use WordNet sense consensus.'
            rows+=new
            index+=len(new)
        if sheet=='Reader and timing':
            cohort=data(f/'paired_cohort.json')
            pairs=blocks(table(f/'paired.csv'),['mode','size'])
            for i,((mode,size),items) in enumerate(pairs.items()):
                models={r['model']:r for r in items}
                fixed=models.get('fixed_eeg')
                row=[index,label('confirmed_fixation_repetition') if i==0 else None,'ZuCo SR' if i==0 else None,
                     'Confirmed native fixation pair' if i==0 else None,MODES[mode],average(size),
                     score(fixed),None,None,score(models.get('pre_control')),score(models.get('dummy')),
                     None,None,2*cohort['pairs'] if i==0 else None,(fixed or {}).get('test_examples'),None,
                     ', '.join(cohort['words']) if i==0 else None,
                     'The same word occurrences contribute to both fixation classes.' if i==0 else None,
                     score(models.get('lda_eeg')),score(models.get('metadata_four'))]
                rows.append((row,i==0))
                index+=1
            if not pairs:
                rows.append(([index,label('confirmed_fixation_repetition'),'ZuCo SR','Confirmed native fixation pair',
                              *([None]*11),'Unavailable. See paired_unavailable.csv.',None,None],True))
                index+=1
        targets = {
            'Sentiment':['sentiment_binary','neutral_nonneutral','sentiment_three_class'],
            'Reader and timing':[f'fixation_{i}_occurrence_median' for i in (150,200,250)],
            'Language and task':['pos','content_function','word_identity5','word_identity10']
        }[sheet]
        index=append_controls(rows,z,targets,'ZuCo SR',index)
        if sheet=='Language and task':
            index=append_controls(rows,t,['semantic_nouns'],'TeCo task 1',index)
        hdr=HEADERS.copy()
        widths=[14,27,17,33,20,16,15,15,33,15,15,17,30,16,20,24,40,40]
        if sheet=='Reader and timing':
            hdr+=['Fixed LDA','Paired word-property']
            widths += [15,18]
        render(wb,sheet,hdr,rows,description,widths)
    numeric=table(z/'numeric.csv')
    headers=['Experiment','Outcome','Dataset','Setup','Averaging','MAE units']
    for model in NUMERIC_NAMES:headers.extend([model+' MAE',model+' R²'])
    headers+=['Example','Method / status']
    headers += [model+' medianAE' for model in NUMERIC_NAMES]
    headers += [model+' correlation r' for model in NUMERIC_NAMES]
    headers += ['Number of evaluated samples']
    rows=[]
    for (target,),records in blocks(numeric,['target']).items():
        for j,((mode,),items) in enumerate(blocks(records,['mode']).items()):
            models={r['model']:r for r in items}
            row=[index,label(target) if j==0 else None,'ZuCo SR' if j==0 else None,MODES[mode],
                 'Individual' if j==0 else None,items[0]['units'] if j==0 else None]
            for model in NUMERIC_MODELS:
                r=models.get(model,{})
                row.extend(r.get(field) for field in ('mean_absolute_error','r2'))
            row.extend([None,'See numeric_unavailable.csv for missing fits.' if len(models)<5 else None])
            for field in ('median_absolute_error','correlation'):
                row.extend(models.get(model,{}).get(field) for model in NUMERIC_MODELS)
            row.append(items[0]['test_events'])
            rows.append((row,j==0))
            index+=1
    render(wb,'Numeric EEG targets',headers,rows,'Individual-trial regression. MAE and median absolute error are in the target units.')
    output.parent.mkdir(parents=True,exist_ok=True)
    wb.save(output)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('results',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    build(args.results,args.output)
