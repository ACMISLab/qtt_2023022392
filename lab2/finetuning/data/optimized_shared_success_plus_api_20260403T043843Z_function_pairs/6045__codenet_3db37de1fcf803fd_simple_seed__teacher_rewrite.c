/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6045
 * Dataset record id: teacher::codenet_3db37de1fcf803fd_simple_seed::whitelist_strict_v1
 * sample_id: codenet_3db37de1fcf803fd_simple_seed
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
void koushin(int H, int *restrict ban) {
    for (int i = 0; i < 5; ++i) {
        int write = H - 1;
        for (int j = H - 1; j >= 0; --j) {
            int v = ban[j * 5 + i];
            if (v != 0) {
                ban[write * 5 + i] = v;
                --write;
            }
        }
        for (int j = write; j >= 0; --j) {
            ban[j * 5 + i] = 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void koushin(int H, int *restrict ban)
{
    if (H <= 0) return;

    const ptrdiff_t row_stride_bytes = (ptrdiff_t)(5 * (ptrdiff_t)sizeof(int32_t));

    for (int col = 0; col < 5; ++col) {
        int32_t packed[/*VLA*/ (size_t)H];
        size_t out = 0;

        int row = 0;
        while (row < H) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(H - row));
            const int32_t *base = (const int32_t *)(ban + (size_t)row * 5u + (size_t)col);
            vint32m1_t v = __riscv_vlse32_v_i32m1(base, row_stride_bytes, vl);
            vbool32_t m_nz = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
            size_t cnt = __riscv_vcpop_m_b32(m_nz, vl);
            if (cnt) {
                vint32m1_t vp = __riscv_vcompress_vm_i32m1(v, m_nz, vl);
                __riscv_vse32_v_i32m1(packed + out, vp, cnt);
                out += cnt;
            }
            row += (int)vl;
        }

        size_t zeros = (size_t)H - out;
        size_t z = 0;
        while (z < zeros) {
            size_t vl = __riscv_vsetvl_e32m1(zeros - z);
            int32_t *base = (int32_t *)(ban + (z * 5u) + (size_t)col);
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vsse32_v_i32m1(base, row_stride_bytes, vz, vl);
            z += vl;
        }

        size_t idx = 0;
        while (idx < out) {
            size_t vl = __riscv_vsetvl_e32m1(out - idx);
            vint32m1_t v = __riscv_vle32_v_i32m1(packed + idx, vl);
            int32_t *base = (int32_t *)(ban + ((zeros + idx) * 5u) + (size_t)col);
            __riscv_vsse32_v_i32m1(base, row_stride_bytes, v, vl);
            idx += vl;
        }
    }
}
