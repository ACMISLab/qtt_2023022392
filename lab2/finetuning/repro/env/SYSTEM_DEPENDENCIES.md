# System Dependencies

Training and semantic evaluation both assume these host tools are already installed and available in `PATH`:

- `python`
- `torchrun`
- `curl`

Semantic evaluation additionally requires:

- `riscv64-none-linux-gnu-gcc` 14.2.0
- `qemu-riscv64` 9.2.0

Validated host versions in the source environment:

- `riscv64-none-linux-gnu-gcc (RISCstar Toolchain 14.2-r2) 14.2.0`
- `qemu-riscv64 version 9.2.0`
- `curl 7.81.0`
