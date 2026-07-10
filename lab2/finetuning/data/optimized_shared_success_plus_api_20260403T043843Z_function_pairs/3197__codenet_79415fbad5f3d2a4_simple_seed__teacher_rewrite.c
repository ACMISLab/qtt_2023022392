/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3197
 * Dataset record id: teacher::codenet_79415fbad5f3d2a4_simple_seed::grounded_direct_v1
 * sample_id: codenet_79415fbad5f3d2a4_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_int
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
void collapse_columns_down(int H, int *restrict b) {
    for (int i = 0; i < 5; ++i) {
        int c = 0;
        for (int j = 0; j < H; ++j) {
            int src = (H - j - 1) * 6 + i;
            if (b[src] == 0) {
                ++c;
            } else if (c > 0) {
                int dst = (H - j + c - 1) * 6 + i;
                b[dst] = b[src];
                b[src] = 0;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void collapse_columns_down(int H, int *restrict b)
{
    if (H <= 0) {
        return;
    }

    const ptrdiff_t stride_bytes = (ptrdiff_t)(-6 * (ptrdiff_t)sizeof(int32_t));

    for (int col = 0; col < 5; ++col) {
        int write_end = H;

        for (int read_end = H; read_end > 0;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)read_end);
            read_end -= (int)vl;

            const int32_t *src =
                (const int32_t *)(b + (read_end + (int)vl - 1) * 6 + col);
            vint32m1_t v = __riscv_vlse32_v_i32m1(src, stride_bytes, vl);
            vbool32_t nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);

            size_t k = (size_t)__riscv_vcpop_m_b32(nz, vl);
            if (k) {
                vint32m1_t packed = __riscv_vcompress_vm_i32m1(v, nz, vl);
                int32_t *dst = (int32_t *)(b + (write_end - 1) * 6 + col);
                __riscv_vsse32_v_i32m1(dst, stride_bytes, packed, k);
                write_end -= (int)k;
            }
        }

        for (int z_end = write_end; z_end > 0;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)z_end);
            z_end -= (int)vl;

            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            int32_t *dst = (int32_t *)(b + (z_end + (int)vl - 1) * 6 + col);
            __riscv_vsse32_v_i32m1(dst, stride_bytes, vz, vl);
        }
    }
}
