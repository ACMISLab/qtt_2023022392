/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5973
 * Dataset record id: teacher::codenet_08603a0d4a67803e_simple_seed::whitelist_strict_v1
 * sample_id: codenet_08603a0d4a67803e_simple_seed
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
void compact_columns_1_to_5(int h, int a[restrict static h + 1][6]) {
    for (int i = 1; i <= 5; ++i) {
        int pos = 0;
        for (int j = 1; j <= h; ++j) {
            int v = a[j][i];
            if (v != -1) {
                a[++pos][i] = v;
            }
        }
        for (int j = pos + 1; j <= h; ++j) {
            a[j][i] = -1;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compact_columns_1_to_5(int h, int a[restrict static h + 1][6])
{
    for (int i = 1; i <= 5; ++i) {
        int pos = 0;

        const ptrdiff_t stride = (ptrdiff_t)(6 * (int)sizeof(a[0][0]));
        for (int j = 1; j <= h; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(h - j + 1));
            vint32m1_t vcol = __riscv_vlse32_v_i32m1((const int32_t *)&a[j][i], stride, vl);
            vbool32_t keep = __riscv_vmsne_vx_i32m1_b32(vcol, -1, vl);
            size_t kept = (size_t)__riscv_vcpop_m_b32(keep, vl);
            if (kept) {
                vint32m1_t vpack = __riscv_vcompress_vm_i32m1(vcol, keep, vl);
                size_t vl_out = __riscv_vsetvl_e32m1(kept);
                __riscv_vsse32_v_i32m1((int32_t *)&a[pos + 1][i], stride, vpack, vl_out);
                pos += (int)kept;
            }
            j += (int)vl;
        }

        for (int j = pos + 1; j <= h; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(h - j + 1));
            vint32m1_t vfill = __riscv_vmv_v_x_i32m1(-1, vl);
            __riscv_vsse32_v_i32m1((int32_t *)&a[j][i], stride, vfill, vl);
            j += (int)vl;
        }
    }
}
