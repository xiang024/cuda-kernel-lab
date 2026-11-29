"""Advisory serialization for this project's GPU experiment scripts."""
import fcntl

def acquire_gpu():
    handle = open('/tmp/cuda-kernel-lab-gpu.lock','a')
    print('Waiting for the project GPU experiment lock...',flush=True)
    fcntl.flock(handle,fcntl.LOCK_EX)
    print('GPU experiment lock acquired.',flush=True)
    return handle
