"""Optional Windows OpenCL accelerator for large batches of point/triangle pairs."""
import ctypes as ct
import threading
import numpy as np

SOURCE = b"""
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL FP_CONTRACT OFF
double edge(double3 w, double3 e) {
    double3 q = w - clamp(dot(w,e)/fmax(dot(e,e),1.e-300),0.,1.)*e;
    return dot(q,q);
}
__kernel void distance3(__global const double *p, __global const double *a,
                        __global const double *ab, __global const double *ac,
                        __global double *out) {
    size_t i = get_global_id(0);
    double3 w = vload3(i,p) - vload3(i,a);
    double3 x = vload3(i,ab), y = vload3(i,ac);
    double3 n = cross(x,y);
    double area = dot(n,n);
    double s = dot(cross(w,y),n), t = dot(cross(x,w),n);
    if (area > 1.e-300 && s >= 0 && t >= 0 && s+t <= area)
        out[i] = fabs(dot(w,n))/sqrt(area);
    else
        out[i] = sqrt(fmin(edge(w,x),fmin(edge(w,y),edge(w-x,y-x))));
}
"""
ptr, size, uint = ct.c_void_p, ct.c_size_t, ct.c_uint
CAPACITY = 200000
_lock = threading.Lock()
_device = None


class Device:
    def __init__(self):
        self.cl = ct.WinDLL("OpenCL.dll", winmode=0x800)
        self.handles = []
        platforms = (ptr * 16)()
        count = uint()
        self.call("GetPlatformIDs", 16, platforms, ct.byref(count))
        for platform in platforms[:count.value]:
            device = ptr()
            if self.cl.clGetDeviceIDs(ptr(platform), ct.c_ulonglong(4), 1, ct.byref(device), None) == 0:
                break
        else:
            raise RuntimeError("No OpenCL GPU")
        name = ct.create_string_buffer(256)
        self.call("GetDeviceInfo", device, 0x102b, size(256), name, None)
        self.name = name.value.decode(errors="replace")
        ctx = self.create("Context", None, 1, ct.byref(device), None, None)
        self.queue = self.create("CommandQueue", ctx, device, ct.c_ulonglong(0))
        prog = self.create("ProgramWithSource", ctx, 1, ct.byref(ct.c_char_p(SOURCE)), None)
        self.call("BuildProgram", prog, 1, ct.byref(device), None, None, None)
        self.kernel = self.create("Kernel", prog, b"distance3")
        self.buffers = []
        for i in range(5):
            buf = self.create("Buffer", ctx, ct.c_ulonglong(1), size(CAPACITY * (24 if i < 4 else 8)), None)
            self.buffers.append(buf)
            self.call("SetKernelArg", self.kernel, i, size(ct.sizeof(ptr)), ct.byref(buf))

    def create(self, kind, *args):
        fn = getattr(self.cl, "clCreate" + kind)
        fn.restype = ptr
        status = ct.c_int()
        handle = ptr(fn(*args, ct.byref(status)))
        if not handle or status.value:
            raise RuntimeError((kind, status.value))
        self.handles.append(("Program" if kind == "ProgramWithSource" else
                             "MemObject" if kind == "Buffer" else kind, handle))
        return handle

    def close(self):
        while self.handles:
            kind, handle = self.handles.pop()
            getattr(self.cl, "clRelease" + kind)(handle)

    def __del__(self):
        if hasattr(self, "handles"):
            self.close()

    def call(self, name, *args):
        code = getattr(self.cl, "cl" + name)(*args)
        if code:
            raise RuntimeError((name, code))

    def distances(self, *rows):
        n = len(rows[0])
        if len(rows) != 4 or not 0 < n <= CAPACITY:
            raise ValueError("Unsupported batch")
        for buf, values in zip(self.buffers, rows):
            data = np.ascontiguousarray(values, dtype=np.float64)
            if data.shape != (n, 3):
                raise ValueError("Expected n by 3")
            self.call("EnqueueWriteBuffer", self.queue, buf, 1, size(0), size(data.nbytes),
                      ptr(data.ctypes.data), 0, None, None)
        self.call("EnqueueNDRangeKernel", self.queue, self.kernel, 1, None, ct.byref(size(n)), None, 0, None, None)
        out = np.empty(n)
        self.call("EnqueueReadBuffer", self.queue, self.buffers[-1], 1, size(0), size(out.nbytes),
                  ptr(out.ctypes.data), 0, None, None)
        if not np.isfinite(out).all():
            raise RuntimeError("Non-finite GPU distances")
        return out


def distances(*rows):
    global _device
    with _lock:
        if _device is False:
            return None
        try:
            if _device is None:
                _device = Device()
            return _device.distances(*rows)
        except (AttributeError, OSError, RuntimeError, ValueError):
            _device = False
            return None
