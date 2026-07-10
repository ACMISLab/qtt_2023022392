/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1948
 * Dataset record id: teacher::codenet_463a860664685ee5_simple_seed::grounded_direct_v1
 * sample_id: codenet_463a860664685ee5_simple_seed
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
int reduce_amount_simple(int a, int *p) {
    while (a >= 500) {
        a = a - 500;
        p[0] = p[0] + 1;
    }
    while (a >= 100) {
        a = a - 100;
        p[1] = p[1] + 1;
    }
    if (a >= 50) {
        a = a - 50;
        p[2] = p[2] + 1;
    }
    return a;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_amount_simple(int a, int *p)
{
    int count500 = 0;
    if (a >= 500) {
        count500 = a / 500;
        a -= count500 * 500;
    }

    int count100 = 0;
    if (a >= 100) {
        count100 = a / 100;
        a -= count100 * 100;
    }

    int count50 = 0;
    if (a >= 50) {
        count50 = 1;
        a -= 50;
    }

    int32_t inc[3];
    inc[0] = (int32_t)count500;
    inc[1] = (int32_t)count100;
    inc[2] = (int32_t)count50;

    int32_t *p32 = (int32_t *)p;
    size_t vl = __riscv_vsetvl_e32m1(3);
    vint32m1_t vp = __riscv_vle32_v_i32m1(p32, vl);
    vint32m1_t vi = __riscv_vle32_v_i32m1(inc, vl);
    vp = __riscv_vadd_vv_i32m1(vp, vi, vl);
    __riscv_vse32_v_i32m1(p32, vp, vl);

    return a;
}
