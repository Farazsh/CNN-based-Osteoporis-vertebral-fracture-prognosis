from pathlib import Path
s=Path('../conditioning_cox/interaction.py').read_text()
s=s.replace("fold=int(sys.argv[1]);g=Cohort(fold).val","fold=int(sys.argv[1]);g=Cohort(fold,enc).val").replace("Path('diagnostics')","Path('diagnostics')/enc").replace('out.mkdir(exist_ok=True)','out.mkdir(parents=True,exist_ok=True)')
s=s[:s.index(' winners=')]+' for n in [0]:\n'+s[s.index('  for seed'):]
s=s.replace('Patient/C{n:02}_S','pilot/{enc}/Free_').replace('net.features(g)',"net.project(g)['3']").replace('return_attention=True','info=True').replace('baseline,w0=', 'baseline,w0,_=').replace('_,w=net','_,w,_=net')
s=s.replace('q=net.query(g.c,g.m)',"q=torch.stack([f(g.c[:,i:i+1]) for i,f in enumerate(net.emb)]+[net.smoke(g.c[:,9].long())],1)+g.m[:,:,None]*net.na")
s=s.replace('   full=grid.diagonal()+direct',"""   zero=net.coord(net.pos3)[None].expand_as(z)
   def reference(x):
    a,_=net.attention(x,zero,g.valid.repeat_interleave(27,1))
    return weighted(a,1,net.qg)[0]@net.head.weight[0,:d]
   q0=torch.stack([f(g.c[:,i:i+1]*0) for i,f in enumerate(net.emb)]+[net.smoke(g.c[:,9].long()*0)],1)
   for v in torch.unique(g.valid,dim=0):
    ix=(g.valid==v).all(1)
    temp=g.valid;g.valid=v.expand_as(temp)
    grid[ix]+=(reference(q0)-reference(q)).double()[None,:]
    g.valid=temp
   full=grid.diagonal()+direct""")
s=s.replace('\nrun()', '\nfor enc in ["Frozen","Cox"]:run()')
Path('cross.py').write_text(s)
