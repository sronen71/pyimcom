"""Build independent lazy CUDA kernels with a shared preamble."""


def raw_kernels(cp, preamble, source):
    """Split consecutive standalone entry points into separate translation units."""
    signature = 'extern "C" __global__ void '
    return tuple(
        cp.RawKernel(f"{preamble}\n{signature}{entry.rstrip()}\n", entry.split("(", 1)[0])
        for entry in source.split(signature)[1:]
    )
