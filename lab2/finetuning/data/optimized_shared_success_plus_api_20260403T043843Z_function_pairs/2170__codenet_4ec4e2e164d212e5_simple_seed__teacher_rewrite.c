/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2170
 * Dataset record id: teacher::codenet_4ec4e2e164d212e5_simple_seed::grounded_direct_v1
 * sample_id: codenet_4ec4e2e164d212e5_simple_seed
 * split: train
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
void compact_columns_1_to_5(int h, int (*restrict a)[6])
{
    for (int i = 1; i <= 5; ++i) {
        int pos = 0;
        for (int j = 1; j <= h; ++j) {
            int v = a[j][i];
            if (v != -1) {
                ++pos;
                a[pos][i] = v;
            }
        }
        for (int j = pos + 1; j <= h; ++j) {
            a[j][i] = -1;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compact_columns_1_to_5(int h, int (*restrict a)[6])
{
    if (h <= 0) {
        return;
    }

    const ptrdiff_t stride_bytes = (ptrdiff_t)(6 * (int)sizeof(int32_t));

    for (int i = 1; i <= 5; ++i) {
        int pos = 0;
        int j = 1;

        while (j <= h) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(h - j + 1));

            const int32_t *in_ptr = (const int32_t *)&a[j][i];
            vint32m1_t v = __riscv_vlse32_v_i32m1(in_ptr, stride_bytes, vl);
            vbool32_t m_valid = __riscv_vmsne_vx_i32m1_b32(v, -1, vl);
            size_t nvalid = __riscv_vcpop_m_b32(m_valid, vl);

            if (nvalid) {
                vint32m1_t packed = __riscv_vcompress_vm_i32m1(v, m_valid, vl);
                size_t vl_out = __riscv_vsetvl_e32m1(nvalid);
                int32_t *out_ptr = (int32_t *)&a[pos + 1][i];
                __riscv_vsse32_v_i32m1(out_ptr, stride_bytes, packed, vl_out);
                pos += (int)nvalid;
            }

            j += (int)vl;
        }

        j = pos + 1;
        while (j <= h) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(h - j + 1));
            vint32m1_t vfill = __riscv_vmv_v_x_i32m1(-1, vl);
            int32_t *out_ptr = (int32_t *)&a[j][i];
            __riscv_vsse32_v_i32m1(out_ptr, stride_bytes, vfill, vl);
            j += (int)vl;
        }
    }
}
