/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6090
 * Dataset record id: teacher::codenet_615c36743556a1fc_simple_seed::whitelist_strict_v1
 * sample_id: codenet_615c36743556a1fc_simple_seed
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
int ready(int x, int r, int c, const int *field, int *_field) {
    for (int i = r - 1; i >= 0; --i) {
        int flip = x & 1;
        for (int j = 0; j < c; ++j) {
            int idx = i * c + j;
            int v = field[idx];
            _field[idx] = flip ? (v == 0 ? 1 : 0) : v;
        }
        x >>= 1;
    }
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int ready(int x, int r, int c, const int *field, int *_field)
{
    for (int i = r - 1; i >= 0; --i) {
        if (c > 0) {
            int flip = x & 1;
            int row_off = i * c;
            const int32_t *in = (const int32_t *)(field + row_off);
            int32_t *out = (int32_t *)(_field + row_off);

            if (!flip) {
                int j = 0;
                while (j < c) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(c - j));
                    vint32m1_t v = __riscv_vle32_v_i32m1(in + j, vl);
                    __riscv_vse32_v_i32m1(out + j, v, vl);
                    j += (int)vl;
                }
            } else {
                int j = 0;
                while (j < c) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(c - j));
                    vint32m1_t v = __riscv_vle32_v_i32m1(in + j, vl);
                    vbool32_t m_zero = __riscv_vmseq_vx_i32m1_b32(v, 0, vl);
                    vint32m1_t vout = __riscv_vmerge_vxm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), 1, m_zero, vl);
                    __riscv_vse32_v_i32m1(out + j, vout, vl);

                    j += (int)vl;
                }
            }
        }

        x >>= 1;
    }
    return 0;
}
