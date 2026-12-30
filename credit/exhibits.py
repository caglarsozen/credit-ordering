"""Generate the empirical exhibits from aggregates only."""
from pathlib import Path
from fractions import Fraction
import csv,json,sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FormatStrFormatter

def write(f,lines):
    f.write_text('\n'.join(lines)+'\n',encoding='utf8',newline='\n')
def rows(f):
    with f.open(encoding='utf8',newline='') as stream:
        return list(csv.DictReader(stream))
def number(t,digits=6):
    return '0' if float(t)==0 else f'{float(t):.{digits}f}'
def line(items):
    return ' & '.join(items)+r' \\'
def draw(path,cert,dest):
    plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':10,
        'xtick.labelsize':9,'ytick.labelsize':9,'axes.linewidth':.65,'axes.spines.right':False,
        'axes.spines.top':False,'pdf.fonttype':42,'ps.fonttype':42,'axes.labelpad':5})
    ink,teal,grey,ochre='#152e49','#006d65','#546572','#a14c1c'
    fig,(ax,pr)=plt.subplots(2,1,figsize=(5.25,3.86),sharex=True)
    fig.subplots_adjust(left=.123,bottom=.136,right=.964,top=.963,hspace=.245)
    lower,upper=[100*z for z in cert['strict_open']]
    observed=100*float(Fraction(cert['observed_fraction']))
    x=[100*float(z['april_share']) for z in path]
    assert sum(int(z['observed']) for z in path)==1 and all(a<b for a,b in zip(x,x[1:]))
    def series(k):return [float(z[k]) for z in path]
    for p in (ax,pr):
        p.set_axisbelow(True)
        p.grid(axis='y',lw=.38,color='#ced6dd')
        p.axvspan(lower,upper,color='#e3f2ef',lw=0,zorder=-5)
        p.axvline(observed,ymax=.836 if p is ax else 1,color=grey,lw=.86,ls=(0,(1.5,2)),zorder=1)
        p.set_xlim(0,100)
        p.tick_params(direction='out',length=3,width=.6)
        p.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.set_ylim(1.008,1.277)
    ax.set_yticks([1.05,1.10,1.15,1.20,1.25])
    ax.plot(x,series('ell_P'),color=ink,lw=1.6)
    ax.plot(x,series('h_Q'),color=ochre,lw=1.23,ls=(0,(4,2)))
    ax.plot(x,series('U_Q'),color=ochre,lw=1.23,ls=(0,(5,1.8,1.4,1.8)))
    ax.set_ylabel('Grade units')
    ax.text(4,1.037,r'$\ell_P$',color=ink,ha='left',va='center',fontsize=11)
    ax.text(91,1.026,r'$h_Q$',color=ochre,ha='center',va='center',fontsize=11)
    ax.text(94,1.142,r'$u_Q$',color=ochre,ha='center',va='center',fontsize=11)
    ax.text((lower+upper)/2,1.264,'Strict increment',color=teal,ha='center',va='center',fontsize=9.5)
    pr.plot(x,series('I_pp'),color=ink,lw=1.7,zorder=4)
    pr.axhline(.01,color=ochre,lw=1,ls=(0,(4,2)),zorder=2)
    pr.text(3,.014,'Tolerance',color=ochre,fontsize=9)
    pr.scatter([observed],[cert['actual_pp']],zorder=5,color=teal,edgecolor='white',lw=.65,s=32)
    pr.annotate('Observed mix\n'+f"{cert['actual_pp']:.4f} points",
        xy=(observed,cert['actual_pp']),xytext=(17,.059),color=teal,
        arrowprops={'arrowstyle':'-','lw':.9,'color':teal},ha='left',va='center',fontsize=9.5)
    pr.set_ylim(-.0045,.089)
    pr.yaxis.set_major_locator(MultipleLocator(.02))
    pr.set_ylabel('Extra cost (pp)')
    pr.set_xlabel('April share of March and April records (%)')
    pr.set_xticks(range(0,101,20))
    fig.savefig(dest/'mixing.pdf',metadata={'CreationDate':None,'ModDate':None,'Title':'Pooling two Indonesian months'})
    fig.savefig(dest/'mixing.png',dpi=360)
    plt.close(fig)

def run(root):
    root=Path(root)
    src=root/'09_Results'
    fd=root/'11_Figures'/'portfolios'
    td=root/'10_Tables'/'portfolios'
    for folder in (fd,td):folder.mkdir(parents=True)
    data=rows(src/'post'/'all_results.csv')
    bykey={(r['period'],r['grade']):r for r in data}
    assert len(bykey)==len(data)==138
    cert=json.loads((src/'mixture'/'certified.json').read_text(encoding='utf8'))
    mix=cert['record_mix']
    draw(rows(src/'mixture'/'path.csv'),mix,fd)
    base=bykey['all','targeted']
    count='limited_fixed_count'
    pooled=bykey['mar_apr',count]
    assert abs(float(pooled['I_pp'])-mix['actual_pp'])<1e-14
    assert all(float(r['I_pp'])==0 for r in data if r['period']=='all')
    scenarios=[('Primary','all','targeted'),('Pooled','mar_apr',count),('Earlier','jan_feb',count),
        ('Full','all',count),('Three','without_2020-01',count),('Cash','half1','selected')]
    vals={}
    for name,period,grade in scenarios:
        r=bykey[period,grade]
        for key in ('N','M','J','I','upper_threshold'):
            fname="Limit" if key=='upper_threshold' else key
            vals['ID'+name+fname]=number(r[key+'_pp'])
        vals['ID'+name+'Total']=f"{int(r['P'])+int(r['Q']):,}"
    for stem,bounds in [('Exact',mix['strict_open']),('Material',mix['material_closed'])]:
        for side,val in zip(('Lo','Hi'),bounds):
            vals['ID'+stem+side]=number(100*val,3)
    vals['IDShare']=number(100*float(Fraction(mix['observed_fraction'])),3)
    vals['IDBalanced']=number(cert['balanced']['actual_pp'])
    write(td/'values.tex',[r'\newcommand{\%s}{%s}'%(k,v) for k,v in vals.items()])
    cases={'full_C':r'C$^+$','clipped_C':r'C$^*$','kernel':r'K'}
    def row(name,r):
        return line([name,cases.get(r['case_with_extension'],r['case_with_extension'])]+
            [number(r[k+'_pp'], 5) for k in ['N','M','J','I','upper_threshold']])
    rules=[('Boosted grade','targeted'),('Matched','matched'),('One change','middle'),
        ('Monthly quotas','batch'),('Six flags','direct'),('Capped flags',count),
        ('Selected flags','limited_selected_count'),('Rank grade','limited_targeted'),
        ('Rank, ordinary','limited_ordinary'),('Rank, matched','limited_matched'),
        ('Rank, one change','limited_middle'),('Cash, fixed','fixed'),('Cash, selected','selected')]
    assert all(bykey['all','targeted'][k]==bykey['all','ordinary'][k] for k in base if k!='grade')
    body=[r'\begin{tabular}{@{}llrrrrr@{}}',r'\toprule',
        line(['Grade','Case','$100N$','$100M$','$100J$',r'$100\mathcal I$','Cut']),r'\midrule']
    for name,grade in rules:
        if grade in [count,'fixed']:body.append(r'\midrule')
        body.append(row(name,bykey['all',grade]))
    write(td/'prices.tex',body+[r'\bottomrule',r'\end{tabular}'])
    body=[r'\begin{tabular}{@{}lrrrrrrr@{}}',r'\toprule',line(['Month and class']+list(map(str,range(7)))),r'\midrule']
    for name,period,grade in [('March','2020-03',count),('April','2020-04',count),
             ('Mar--Apr','mar_apr',count),('Jan--Apr','all',count),('Primary','all','targeted')]:
        if name in ['Mar--Apr','Primary']:body.append(r'\midrule')
        for k in ['P','Q']:
            r=bykey[period,grade]
            body.append(line([name+r' $'+k+'$']+[r[k+str(j)] for j in range(7)]))
    write(td/'counts.tex',body+[r'\bottomrule',r'\end{tabular}'])
    body=[r'\begin{tabular}{@{}lrrrrrr@{}}',r'\toprule',
        line(['Window',r'$\ell_P$',r'$h_Q$',r'$u_Q$',r'$100N$',r'$100M$',r'$100J$']),r'\midrule']
    windows=[('Jan','2020-01'),('Feb','2020-02'),('Mar','2020-03'),('Apr','2020-04'),
          ('Jan--Feb','jan_feb'),('Mar--Apr','mar_apr'),('Feb--Apr','without_2020-01'),
          ('Jan, Mar, Apr','without_2020-02'),('Jan, Feb, Apr','without_2020-03'),
          ('Jan--Mar','without_2020-04'),('Jan--Apr','all')]
    for label,window in windows:
        r=bykey[window,count]
        u=[float(Fraction(v)) for v in cert['strip'][window]]
        assert len(u)==3 and abs(u[0]-(float(r['m'])-6*float(r['p']))/(1-float(r['p'])))<1e-12
        body.append(line([label]+[number(v,4) for v in u]+[number(r[k+'_pp'],5) for k in 'NMJ']))
    write(td/'periods.tex',body+[r'\bottomrule',r'\end{tabular}'])
    print('4 table fragments and 2 figures generated.',vals)
if __name__=='__main__':run(sys.argv[1])
