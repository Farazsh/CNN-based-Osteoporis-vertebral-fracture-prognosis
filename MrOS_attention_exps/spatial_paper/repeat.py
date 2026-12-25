from pathlib import Path
for name in ['cross','spatial','occlude','extra']:
 s=Path(name+'.py').read_text()
 for a,b in [('pilot/{enc}/Free_{seed}/fold{fold}', 'internal/outer{fold}/Free_{seed}/refit'),('benchmark/{enc}/Image_{seed}/fold{fold}','internal/outer{fold}/Image_{seed}/refit'),("Path('maps')","Path('inner_maps')"),("Path('diagnostics')","Path('inner_diagnostics')"),('maps/{enc}', 'inner_maps/{enc}'),('from spatial import','from inner_spatial import'),('["Frozen","Cox"]','["Frozen"]'),("['Frozen','Cox']","['Frozen']")]:
  s=s.replace(a,b)
 Path('inner_'+name+'.py').write_text(s)
