/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3979
 * Dataset record id: teacher::codenet_988f98d02cc4699c_simple_seed::grounded_direct_v1
 * sample_id: codenet_988f98d02cc4699c_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int accumulate_major_columns(const int *b, int r, int c, int k) {
    int cnt = 0;
    if (k != r) {
        return 0;
    }
    for (int col = 0; col < c; col++) {
        int t = 0;
        for (int row = 0; row < r; row++) {
            t += *(b + row * c + col);
        }
        if (t > r - t) {
            cnt += t;
        }
    }
    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_major_columns(const int *b, int r, int c, int k)
{
    if (k != r) {
        return 0;
    }

    int col = 0;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)c);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    while (col < c) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(c - col));
        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

        for (int row = 0; row < r; row++) {
            const int32_t *p = (const int32_t *)(b + row * c + col);
            vint32m1_t v = __riscv_vle32_v_i32m1(p, vl);
            vsum = __riscv_vadd_vv_i32m1(vsum, v, vl);
        }

        vint32m1_t vthr = __riscv_vrsub_vx_i32m1(vsum, r, vl);
        vbool32_t m_major = __riscv_vmsgt_vv_i32m1_b32(vsum, vthr, vl);
        vint32m1_t vsel =
            __riscv_vmerge_vvm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), vsum, m_major, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vsel, vl);

        col += (int)vl;
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    int cnt;
    __riscv_vse32_v_i32m1(&cnt, vred, 1);
    return cnt;
}
