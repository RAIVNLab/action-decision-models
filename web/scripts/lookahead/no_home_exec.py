"""Inherited Landlock write isolation for collection jobs (writes only under the campaign root, /tmp, /dev/shm and GPU nodes).

Sets no_new_privs, which verify_cuda_threadname.py requires before its LD_PRELOAD exec.
HOME is never reassigned or made writable.
"""
import ctypes, errno, json, os, platform, re, stat, sys, time
from pathlib import Path

FAST1K = Path(os.environ['LOOKAHEAD_CAMPAIGN_ROOT'])  # campaign root holding jobs/<FAST1K_JOB> (set by launch.sbatch)


# --- Fail-closed inherited Linux Landlock write isolation; HOME is never reassigned (was write_guard.py) ---------
def landlock_abi():
    if platform.machine() not in {'x86_64','aarch64'}:raise RuntimeError('Unreviewed Landlock syscall architecture')
    libc=ctypes.CDLL(None,use_errno=True);abi=libc.syscall(444,0,0,1)
    if abi<3:raise RuntimeError('Linux Landlock ABI >= 3 required for write/create/delete/rename/truncate isolation; process launch forbidden')
    return abi

def restrict_writes(paths):
    abi=landlock_abi();libc=ctypes.CDLL(None,use_errno=True)
    # Read/execute are deliberately unrestricted. File data writes, creation,
    # deletion, rename and truncation are denied outside the allowed roots.
    # This does not claim isolation of every possible filesystem metadata operation.
    mask=(1<<1)|sum(1<<bit for bit in range(4,13))
    if abi>=2:mask|=1<<13
    if abi>=3:mask|=1<<14
    class Ruleset(ctypes.Structure):_fields_=[('handled_access_fs',ctypes.c_uint64)]
    class Beneath(ctypes.Structure):_pack_=1;_fields_=[('allowed_access',ctypes.c_uint64),('parent_fd',ctypes.c_int32)]
    attr=Ruleset(mask);fd=libc.syscall(444,ctypes.byref(attr),ctypes.sizeof(attr),0)
    if fd<0:raise OSError(ctypes.get_errno(),'Landlock create failed')
    allowed=[]
    try:
        for path in paths:
            path=Path(path).resolve()
            if path.is_relative_to(Path.home().resolve()):raise ValueError('Home cannot be a writable root')
            kind=path.stat().st_mode
            # Character devices require data writes, never truncate/create access.
            access=mask if stat.S_ISDIR(kind) else ((1<<1) if stat.S_ISCHR(kind) else (1<<1)|(1<<14))
            target=os.open(path,os.O_PATH|os.O_CLOEXEC)
            try:
                rule=Beneath(access,target)
                if libc.syscall(445,fd,1,ctypes.byref(rule),0)<0:raise OSError(ctypes.get_errno(),'Landlock path rule failed')
            finally:os.close(target)
            allowed.append(str(path))
        if libc.prctl(38,1,0,0,0)!=0:raise OSError(ctypes.get_errno(),'no_new_privs failed')
        if libc.syscall(446,fd,0)!=0:raise OSError(ctypes.get_errno(),'Landlock restrict failed')
    finally:os.close(fd)
    return dict(verified=True,landlock_abi=abi,writable_paths=allowed,home_reassigned=False,home_writable=False,inherited_by_all_children=True,scope="file data writes/create/delete/rename/truncate")


def device_paths(dev=Path('/dev')):
    nodes = [dev/'null', dev/'zero']
    nodes += [n for n in sorted(dev.glob('nvidia*')) if re.fullmatch(r'nvidia(?:[0-9]+|ctl|-uvm|-uvm-tools|-modeset)', n.name)]
    caps = dev/'nvidia-caps'
    if caps.is_dir():
        nodes += [p for p in sorted(caps.iterdir()) if re.fullmatch(r'nvidia-cap[0-9]+', p.name)]
    for n in nodes:
        if n.is_symlink() or not stat.S_ISCHR(n.stat().st_mode):
            raise ValueError(f'Unexpected device node {n}')
    names = {n.name for n in nodes}
    if not ('nvidiactl' in names and 'nvidia-uvm' in names and any(re.fullmatch(r'nvidia[0-9]+', x) for x in names)):
        raise ValueError('Required NVIDIA character devices absent')
    return nodes


def main():
    command = sys.argv[1:]
    if command[:1] == ['--']:
        command = command[1:]
    job = os.environ.get('SLURM_JOB_ID', '')
    if not job.isdecimal() or f'/job_{job}/' not in Path('/proc/self/cgroup').read_text():
        raise ValueError('Must run inside its own Slurm allocation')
    tmp = Path(os.environ['TMPDIR']); tmp.mkdir(parents=True, exist_ok=True)
    # /proc: the NVIDIA driver names its threads via /proc/self/task/<tid>/comm. Allowing
    # that natively replaces the driver-610-specific LD_PRELOAD adapter (driver upgraded
    # in the 2026-10-13 maintenance). Home stays unwritable.
    paths = [FAST1K, Path('/tmp'), Path('/dev/shm'), Path('/proc')] + device_paths()
    proof = restrict_writes(paths)
    out = FAST1K/'jobs'/os.environ['FAST1K_JOB']/'isolation'/f'{job}.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(proof, epoch=time.time(), job_id=job, command=command), indent=1))
    os.execvp(command[0], command)


if __name__ == '__main__':
    main()
