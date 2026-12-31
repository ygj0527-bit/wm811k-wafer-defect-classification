"""Download pinned public Kaggle release; no login required on verified source."""
import urllib.request,zipfile,hashlib,shutil
from pathlib import Path
archive=Path('wm811k_v1.zip')
target=Path('LSWMD.pkl')
archive_sha='0e4bd4316a110a04e475a88071f5e1c7fe4303b12ee53c851d2cae4d995a93e2'
pickle_sha='1d04fccb3dd3176b276878b926b20fead7e077c5751e4d353ea9741a5e7b5c65'
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
if not target.exists():
 if not archive.exists():
  tmp=archive.with_suffix('.zip.part')
  urllib.request.urlretrieve('https://www.kaggle.com/api/v1/datasets/download/qingyi/wm811k-wafer-map',tmp)
  assert sha(tmp)==archive_sha,'unexpected zip hash; stop rather than loading another version'
  tmp.replace(archive)
 assert sha(archive)==archive_sha
 with zipfile.ZipFile(archive) as z:
  assert z.namelist()==['LSWMD.pkl'] and z.getinfo('LSWMD.pkl').file_size==2095505977
  tmp=target.with_suffix('.pkl.part')
  with z.open('LSWMD.pkl') as src,tmp.open('wb') as dst:shutil.copyfileobj(src,dst,1024*1024)
  assert sha(tmp)==pickle_sha
  tmp.replace(target)
assert sha(target)==pickle_sha,'unexpected pkl hash; loader must stop'
print('Pinned file:',target.name,target.stat().st_size,pickle_sha)
