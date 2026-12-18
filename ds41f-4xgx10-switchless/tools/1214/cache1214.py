"""Free page cache on staged 1214 data without reading the files."""
from pathlib import Path
import os
root = Path.home() / 'dsgb10/w1214'
def show():
    print(' '.join(line.strip() for line in open('/proc/meminfo') if line.startswith(('MemFree:','MemAvailable:'))))
show()
for folder in [root,root/'checkpoint',root/'export0',root/'export1',root/'rollback-v41']:
    for name in folder.glob('*'):
        if name.is_symlink() or not name.is_file() or name.stat().st_size < 512*1024:
            continue
        with name.open('rb') as f:
            os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)
show()
