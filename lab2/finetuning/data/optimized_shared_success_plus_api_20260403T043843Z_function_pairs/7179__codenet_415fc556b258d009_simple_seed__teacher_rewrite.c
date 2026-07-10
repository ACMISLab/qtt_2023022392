/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7179
 * Dataset record id: teacher::codenet_415fc556b258d009_simple_seed::whitelist_strict_v1
 * sample_id: codenet_415fc556b258d009_simple_seed
 * split: val
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_int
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
void compact_nonzero_down(int H, int W, int *restrict ban) {
    for (int i = 0; i < W; ++i) {
        int write = H - 1;
        for (int j = H - 1; j >= 0; --j) {
            int v = ban[j * W + i];
            if (v != 0) {
                ban[write * W + i] = v;
                --write;
            }
        }
        for (int j = write; j >= 0; --j) {
            ban[j * W + i] = 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compact_nonzero_down(int H, int W, int *restrict ban)
{
    if (H <= 0 || W <= 0) {
        return;
    }

    const ptrdiff_t stride = (ptrdiff_t)W * (ptrdiff_t)sizeof(int32_t);
    const ptrdiff_t neg_stride = -stride;

    for (int col = 0; col < W; ++col) {
        int write = H - 1;

        for (int j = H - 1; j >= 0;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(j + 1));
            const int32_t *in = (const int32_t *)(ban + (ptrdiff_t)j * W + col);
            vint32m1_t v = __riscv_vlse32_v_i32m1(in, neg_stride, vl);

            vbool32_t nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
            size_t cnt = __riscv_vcpop_m_b32(nz, vl);
            if (cnt) {
                vint32m1_t packed = __riscv_vcompress_vm_i32m1(v, nz, vl);
                size_t vlw = __riscv_vsetvl_e32m1(cnt);
                int32_t *out = (int32_t *)(ban + (ptrdiff_t)write * W + col);
                __riscv_vsse32_v_i32m1(out, neg_stride, packed, vlw);
                write -= (int)cnt;
            }

            j -= (int)vl;
        }

        for (int r = write; r >= 0;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(r + 1));
            vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
            int32_t *out = (int32_t *)(ban + (ptrdiff_t)r * W + col);
            __riscv_vsse32_v_i32m1(out, neg_stride, z, vl);
            r -= (int)vl;
        }
    }
}
