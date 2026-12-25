from variants import *
def results(net,g):
 z=net(g)
 return z,torch.cat([g.loss(z).view(1),ranking(z,g.comp)])
def train(cohort,fold,path):
 cfg=json.loads((path/'config.json').read_text())
 torch.manual_seed(cfg['seed'])
 net=Variant(cfg).cuda()
 tr,va=cohort.train,cohort.val
 opt=torch.optim.AdamW(net.parameters(),lr=cfg['lr'],weight_decay=cfg['wd'])
 b=-1
 prefix=path/f'fold{fold}'
 prefix.mkdir(exist_ok=True)
 tic=time.time()
 with (prefix/'epochs.csv').open('w') as stream:
  w=csv.writer(stream)
  w.writerow(['step','epoch','objective','train_loss','train_auc','train_c','val_loss','val_auc','val_c','grad_norm','lr','best_epoch','elapsed_s'])
  for epoch in range(1,101):
   net.train(); opt.zero_grad(set_to_none=True)
   loss=tr.loss(net(tr))+net.penalty;loss.backward()
   norm=nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
   opt.step();net.eval()
   with torch.no_grad():
    _,a=results(net,tr)
    val_pred,v=results(net,va)
    rec=torch.cat([loss.view(1),a,v,norm.view(1)]).tolist()
    assert np.isfinite(rec).all()
    if rec[5]>b:
     b=rec[5];chosen=epoch;state=copy.deepcopy(net.state_dict());expected=val_pred.clone()
    w.writerow([epoch,epoch,*rec,cfg['lr'],chosen,round(time.time()-tic,3)])
    stream.flush()
   if epoch-chosen>=12:break
 with torch.no_grad():
  file=prefix/'best.pt'
  torch.save(dict(state=state,fold=fold,epoch=chosen,settings=cfg,stats=cohort.stats),file)
  saved=torch.load(file,weights_only=True,map_location='cuda')
  net.load_state_dict(saved['state']);net.eval()
  fit,a=results(net,tr)
  pred,v=results(net,va)
  torch.testing.assert_close(pred,expected,rtol=0,atol=1e-6)
  assert abs(float(v[1])-b)<1e-9
  baseline=(1/(tr.risk@fit.double().exp())).sum()
  prob=-torch.expm1(-baseline*pred.double().exp())
  assert torch.isfinite(prob).all()
  both=va.valid.all(1)
  scores=[]
  for j in [0,1]:
   valid=va.valid.clone();valid[both,1-j]=False
   z=net(va,valid=valid)
   torch.testing.assert_close(z[~both],pred[~both])
   scores.append(z.cpu().numpy())
  np.savez_compressed(prefix/'validation.npz',ids=va.ids,raw=cohort.raw[cohort.test],times=tr.t,events=tr.e,fit=fit.cpu().numpy(),t=va.t,e=va.e,cnn=va.binary,levels=va.valid.cpu().numpy(),z=pred.cpu().numpy(),risk=prob.cpu().numpy(),L1=scores[0],L2=scores[1])
  detail=dict(best_epoch=chosen,epochs=epoch,train_n=len(tr.ids),train_events=int(tr.e.sum()),val_n=len(va.ids),val_events=int(va.e.sum()),binary_n=int(va.binary.sum()),params=sum(p.numel() for p in net.parameters()),baseline=float(baseline),replay_max_error=float((pred-expected).abs().max()),duration=round(time.time()-tic,2))
  for key,val in zip(['train_loss','train_auc','train_c','val_loss','val_auc','val_c'],torch.cat([a,v]).tolist()):detail[key]=val
  (prefix/'metrics.tmp').write_text(json.dumps(detail))
  (prefix/'metrics.tmp').replace(prefix/'metrics.json')
  print(time.ctime(),path.name,fold,detail,flush=True)
if __name__=='__main__':
 fold=int(sys.argv[1]);cohort=Cohort(fold)
 while not Path('STOP').exists():
  if Path('task').exists():
   p=Path(Path('task').read_text())
   if not (p/f'fold{fold}/metrics.json').exists():
    train(cohort,fold,p)
    continue
  time.sleep(.15)
