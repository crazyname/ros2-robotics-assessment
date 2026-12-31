"""Exact previous green package closure; no install, apt update, or package scripts."""
import hashlib,json,os,re,stat,subprocess,sys
from pathlib import Path
from urllib.parse import urlsplit

d=Path(sys.argv[1]).resolve(strict=True)
if os.getuid()==0 or d.parent!=Path(os.environ['RUNNER_TEMP']).resolve(strict=True):
    raise SystemExit('M1 Nav2 expects a non-root job-only scratch directory')
lock={}
for name,ver,origin,suite,size,sha in (x.split() for x in (d/'nav2.lock').read_text().splitlines()):
    if name in lock or not re.fullmatch(r'[a-f0-9]{64}',sha): raise SystemExit('bad exact Nav2 lock')
    lock[name]=(ver,origin,suite,int(size),sha)
# The two omitted dev .debs contain only headers/linker symlinks, no codec runtime.
if len(lock)!=20 or sum(r[3] for r in lock.values())!=7_237_654:
    raise SystemExit('wrong exact Nav2 closure')
debs=d/'nav2-debs'
overlay=d/'overlay'
record=d/'capture'/'nav2-proof.json'
site=lambda origin:'packages.ros.org' if origin=='ROS' else 'archive.ubuntu.com'
keys={'ROS':('ros2','C1CF6E31E6BADE8868B172B4F42ED6FBAB17C654'),
      'Ubuntu':('ubuntu','F6ECB3762474EDA9D21B7022871920D1991BC93C')}

def digest(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def deb_manifest():
    out={}
    for p in sorted(debs.iterdir()):
        st=p.lstat()
        if p.suffix!='.deb' or not stat.S_ISREG(st.st_mode) or not 0<st.st_size<=2_000_000:
            raise SystemExit('unexpected Nav2 archive entry')
        h=digest(p)
        matches=[n for n,r in lock.items() if (st.st_size,h)==r[3:]]
        if len(matches)!=1 or matches[0] in out: raise SystemExit('Nav2 archive hash/size mismatch')
        name=matches[0]
        fields=[subprocess.check_output(['/usr/bin/dpkg-deb','-f',str(p),k],text=True,timeout=8).strip()
                for k in ('Package','Version','Architecture')]
        if fields[:2]!=[name,lock[name][0]] or fields[2] not in ('amd64','all'):
            raise SystemExit('wrong exact Nav2 package identity')
        out[name]=dict(filename=p.name,version=fields[1],architecture=fields[2],bytes=st.st_size,sha256=h)
    if out.keys()!=lock.keys():raise SystemExit('incomplete exact Nav2 archive set')
    return out

def overlay_digest():
    rows={}
    for p in sorted(overlay.rglob('*')):
        st=p.lstat();mode=st.st_mode
        if stat.S_ISREG(mode): item=['file',st.st_size,digest(p)]
        elif stat.S_ISDIR(mode): item=['directory']
        elif stat.S_ISLNK(mode): item=['symlink',os.readlink(p)]
        else: raise SystemExit('unexpected node in temporary Nav2 overlay')
        rows[str(p.relative_to(overlay))]=[stat.S_IMODE(mode),*item]
    return hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest(),len(rows)

def codec_manifest():
    import apt
    cache=apt.Cache(memonly=True)
    root=Path('/usr/lib/x86_64-linux-gnu')
    rows={}
    for owner,names in (
        ('liblcms2-2',('liblcms2.so.2',)),('libjxl0.7',('libjxl.so.0.7','libjxl_threads.so.0.7'))):
        pkg=owner+':amd64'
        installed=cache[owner].installed if owner in cache else None
        if not installed or installed.architecture!='amd64' or not any(
            o.trusted and o.origin=='Ubuntu' and o.archive in ('noble','noble-updates','noble-security') and
            o.site in ('archive.ubuntu.com','security.ubuntu.com') for o in installed.origins):
            raise SystemExit('missing signed stock Nav2 runtime codec: '+pkg)
        version=installed.version
        checks=subprocess.check_output(['/usr/bin/dpkg-query','--control-show',pkg,'md5sums'],text=True,timeout=8)
        for name in names:
            p=(root/name).resolve(strict=True)
            if p.parent!=root or not p.is_file() or any(q.stat().st_uid!=0 or q.stat().st_mode&0o022 for q in (p,*p.parents)):
                raise SystemExit('untrusted stock Nav2 runtime path: '+name)
            rel={str(p).removeprefix('/'),str(p).removeprefix('/usr/')}
            md5=hashlib.md5(p.read_bytes(),usedforsecurity=False).hexdigest()
            hits=[row.split()[0] for row in checks.splitlines() if len(row.split())==2 and row.split()[1] in rel]
            if hits!=[md5]:raise SystemExit('stock Nav2 runtime differs from installed package bytes: '+name)
            code=subprocess.check_output(['/usr/bin/readelf','-d','--',str(p)],text=True,timeout=8)
            if re.findall(r'\(SONAME\).*?\[([^\]]+)\]',code)!=[name]:
                raise SystemExit('unexpected stock Nav2 runtime SONAME: '+name)
            rows[name]=dict(path=str(p),sha256=digest(p),owner=pkg,version=version)
    return rows

if sys.argv[2]=='verify':
    saved=json.loads(record.read_text())
    codecs=codec_manifest()
    if deb_manifest()!=saved['packages'] or list(overlay_digest())!=saved['overlay'] or codecs!=saved['runtime_codecs']:
        raise SystemExit('Nav2 staged input changed before the read-only sandbox mount')
    (d/'fixture'/'nav2-runtime-codecs.json').write_text(json.dumps(codecs,sort_keys=True)+'\n')
    raise SystemExit(0)
if sys.argv[2]!='stage': raise SystemExit('bad M1 Nav2 stage')

import apt
cache=apt.Cache(memonly=True)
mismatches=[]
for name,(ver,origin,suite,size,sha) in lock.items():
    matches=[v for v in cache[name].versions if v.version==ver and v.architecture in ('amd64','all')] if name in cache else []
    if len(matches)!=1:
        mismatches.append(name+'='+ver+': exact version absent');continue
    v=matches[0];origins=[o for o in v.origins if o.site]
    if (not origins or not all(o.trusted and o.origin==origin and o.archive==suite and
            o.site==site(origin) and o.component in (('main',) if origin=='ROS' else ('main','universe')) for o in origins)
            or v.size!=size or v.record['SHA256']!=sha
            or not v.uris or any(urlsplit(u).scheme not in ('http','https') or
            urlsplit(u).hostname!=site(origin) or urlsplit(u).username is not None for u in v.uris)):
        mismatches.append(name+'='+ver+': signed source/hash metadata differs')
if mismatches: raise SystemExit('M1_NAV2_LOCK_BLOCKED\n'+'\n'.join(mismatches))
for origin,suite in sorted({(r[1],r[2]) for r in lock.values()}):
    canonical,fingerprint=keys[origin]
    candidates=list(Path('/var/lib/apt/lists').glob(site(origin)+'_*dists_'+suite+'_InRelease'))
    if len(candidates)!=1: raise SystemExit('missing exact signed release metadata: '+origin+'/'+suite)
    r=subprocess.run(['/usr/bin/gpgv','--keyring','/usr/share/keyrings/'+canonical+'-archive-keyring.gpg',
                      '--status-fd=1',str(candidates[0])],text=True,capture_output=True,timeout=10)
    if r.returncode or fingerprint not in re.findall(r'\[GNUPG:\] VALIDSIG ([A-F0-9]+)',r.stdout):
        raise SystemExit('incorrect signed release metadata: '+origin+'/'+suite)

codecs=codec_manifest()
debs.mkdir(); overlay.mkdir()
args=['/usr/bin/apt-get','-q','-o','Acquire::Retries=1','-o','Acquire::http::Timeout=15',
      '-o','Acquire::https::Timeout=15','-o','Acquire::http::AllowRedirect=false',
      '-o','Acquire::https::AllowRedirect=false','-o','APT::Get::AllowUnauthenticated=false',
      '-o','Dir::Cache::pkgcache=','-o','Dir::Cache::srcpkgcache=',
      'download',*[n+'='+r[0] for n,r in lock.items()]]
result=subprocess.run(args,cwd=debs,text=True,capture_output=True,timeout=130)
if result.returncode:
    for line in (result.stdout+result.stderr).splitlines():
        if line.startswith(('Err:', 'E:', 'W:')): print(re.sub(r'\S+://\S+','[official-source]',line)[:240])
    raise SystemExit('M1 exact Nav2 archives unavailable; no alternative selected')
packages=deb_manifest()
for n,info in sorted(packages.items()):
    subprocess.run(['/usr/bin/dpkg-deb','-x',str(debs/info['filename']),str(overlay)],check=True,timeout=12)
(overlay/'usr/lib').mkdir(parents=True,exist_ok=True)
proof=dict(packages=packages,overlay=list(overlay_digest()),runtime_codecs=codecs,source='green-49791191837',
           signed_origins={k:v[1] for k,v in keys.items()},installation_performed=False)
record.write_text(json.dumps(proof,sort_keys=True)+'\n')
print('M1_NAV2_LOCKED_OVERLAY_PASS',len(packages),sum(v['bytes'] for v in packages.values()),flush=True)
