/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3025
 * Dataset record id: teacher::codenet_702d7b146b758b64_simple_seed::grounded_direct_v1
 * sample_id: codenet_702d7b146b758b64_simple_seed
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
int sum_and_clear_row_segment(int *restrict field, int width, int h, int st, int ed, int cnt) {
    int res = 0;
    if (cnt >= 3) {
        int *restrict row = field + h * width;
        for (int i = st; i <= ed; ++i) {
            res += row[i];
            row[i] = 0;
        }
    }
    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sum_and_clear_row_segment(int *restrict field, int width, int h, int st, int ed, int cnt)
{
    if (cnt < 3) {
        return 0;
    }

    int *restrict row = field + h * width;
    int n = ed - st + 1;
    if (n <= 0) {
        return 0;
    }

    int32_t *p = (int32_t *)(row + st);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    for (; i + (int)vlmax <= n; i += (int)vlmax) {
        size_t vl = vlmax;
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(p + i), vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
        __riscv_vse32_v_i32m1(p + i, vzero, vl);
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    size_t vl1 = __riscv_vsetvl_e32m1(1);
    int32_t res = 0;
    __riscv_vse32_v_i32m1(&res, vred, vl1);

    for (; i < n; ++i) {
        res += p[i];
        p[i] = 0;
    }

    return (int)res;
}
