"""可选的推理示例。仅替换同一组权重的前向计算，保留标准化、特征与补偿接口。"""
from functools import lru_cache
import numpy as np


def create(device, w):
    """返回 (设备说明, 推理函数)。函数输入标准化的 (27,) 数组，返回 (3,) 修正量。
    其他硬件可在此接入自己的框架，逐层计算 tanh(z @ Wi + bi)，最后一层只做线性映射。
    """
    if device.split(':')[0] in ('gpu', 'accelerator'):
        return opencl_net(device, w)
    raise ValueError(f'尚未接入设备 {device}，请检查 P2_DEVICE 或在 src/accelerator.py 中适配。')


# 以下是 OpenCL 示例。默认 NumPy 方式无需安装 pyopencl。
KERNEL = r"""
#ifdef USE_DOUBLE
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
typedef double real;
#else
typedef float real;
#endif
__kernel void hidden(__global const real *x, __global const real *W,
                     __global const real *b, __global real *a, const ulong N, const ulong H) {
    size_t j = get_global_id(0);
    real t = b[j];
    for(size_t i=0; i<N; ++i) t += x[i] * W[i*H+j];
    a[j] = tanh(t);
}
__kernel void output3(__global const real *a, __global const real *W,
                      __global const real *b, __global real *y, const ulong H) {
    size_t axis = get_group_id(0), j = get_local_id(0);
    __local real partial[64];
    real sum = 0;
    for(size_t i=j; i<H; i+=64) sum += a[i]*W[i*3+axis];
    partial[j] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for(int n=32; n>0; n/=2) {
        if(j<n) partial[j] += partial[j+n];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if(j==0) y[axis] = partial[0]+b[axis];
}
"""


@lru_cache(maxsize=1)
def runtime(device):
    try:
        import pyopencl as cl
    except ImportError as exc:
        raise ValueError('OpenCL 示例需要 pyopencl，请按 README 安装或检查设备设置。') from exc
    kind, _, index = device.partition(':')
    flag = cl.device_type.GPU if kind == 'gpu' else cl.device_type.ACCELERATOR
    devices = [d for p in cl.get_platforms() for d in p.get_devices() if d.type & flag]
    if not devices or (':' in device and (not index.isdecimal() or int(index) >= len(devices))):
        raise ValueError(f'未找到 {device}。请检查设备、编号和 OpenCL 驱动，未切换至其他设备。')
    dev = devices[int(index)] if index else max(devices, key=lambda d: (bool(d.double_fp_config), d.global_mem_size))
    ctx = cl.Context([dev])
    double = bool(dev.double_fp_config)
    dtype = np.dtype('float64' if double else 'float32')
    prog = cl.Program(ctx, KERNEL).build(options=['-DUSE_DOUBLE'] if double else [])
    label = f'{kind} / {dev.name.strip()} / {dtype.name}'
    print('网络推理设备', label, flush=True)
    return label, cl, ctx, prog, dtype


def opencl_net(device, w):
    label, cl, ctx, prog, dtype = runtime(device)
    queue = cl.CommandQueue(ctx)
    hidden = cl.Kernel(prog, 'hidden')
    output = cl.Kernel(prog, 'output3')
    mem = cl.mem_flags
    def upload(name):
        return cl.Buffer(ctx, mem.READ_ONLY | mem.COPY_HOST_PTR,
                         hostbuf=np.ascontiguousarray(w[name], dtype=dtype))
    # 在设备端逐层传递中间结果，每次只传入 27 维特征并取回三轴修正量。
    x = cl.Buffer(ctx, mem.READ_ONLY, 27*dtype.itemsize)
    layers = []
    i = 1
    while f'W{i+1}' in w:
        n, m = w[f'W{i}'].shape
        buf = cl.Buffer(ctx, mem.READ_WRITE, m*dtype.itemsize)
        layers.append((n, m, upload(f'W{i}'), upload(f'b{i}'), buf))
        i += 1
    Wout, bout = upload(f'W{i}'), upload(f'b{i}')
    y = cl.Buffer(ctx, mem.WRITE_ONLY, 3*dtype.itemsize)

    def predict(z):
        cl.enqueue_copy(queue, x, np.ascontiguousarray(z, dtype=dtype))
        a = x
        for n, m, W, b, buf in layers:
            hidden(queue, (m,), None, a, W, b, buf, np.uint64(n), np.uint64(m))
            a = buf
        output(queue, (192,), (64,), a, Wout, bout, y, np.uint64(m))
        result = np.empty(3, dtype=dtype)
        cl.enqueue_copy(queue, result, y, is_blocking=True)
        return result.astype(float, copy=False)
    return label, predict
