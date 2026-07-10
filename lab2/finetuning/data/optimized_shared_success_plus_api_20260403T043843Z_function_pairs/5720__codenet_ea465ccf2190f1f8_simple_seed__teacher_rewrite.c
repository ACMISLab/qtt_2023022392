/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5720
 * Dataset record id: teacher::codenet_ea465ccf2190f1f8_simple_seed::grounded_direct_v1
 * sample_id: codenet_ea465ccf2190f1f8_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void fenwick_point_add(int *tree, int n, int where, int val) {
    if (where < 1) {
        where = 1;
    }
    for (int idx = where; idx <= n; idx += (idx & -idx)) {
        *(tree + idx) += val;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fenwick_point_add(int *tree, int n, int where, int val)
{
    if (where < 1) {
        where = 1;
    }

    int idx = where;
    int32_t *t32 = (int32_t *)tree;

    while (idx <= n) {
        uint32_t off_buf[32];
        int count = 0;

        while (idx <= n && count < (int)(sizeof(off_buf) / sizeof(off_buf[0]))) {
            off_buf[count++] = (uint32_t)idx * (uint32_t)sizeof(int32_t);
            idx += (idx & -idx);
        }

        int i = 0;
        while (i < count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
            vuint32m1_t voff = __riscv_vle32_v_u32m1(off_buf + i, vl);

            vint32m1_t v = __riscv_vluxei32_v_i32m1(t32, voff, vl);
            v = __riscv_vadd_vx_i32m1(v, (int32_t)val, vl);
            __riscv_vsuxei32_v_i32m1(t32, voff, v, vl);

            i += (int)vl;
        }
    }
}
