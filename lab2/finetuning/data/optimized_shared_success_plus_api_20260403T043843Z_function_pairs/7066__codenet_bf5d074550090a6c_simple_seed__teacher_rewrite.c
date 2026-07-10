/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7066
 * Dataset record id: teacher::codenet_bf5d074550090a6c_simple_seed::grounded_direct_v1
 * sample_id: codenet_bf5d074550090a6c_simple_seed
 * split: val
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
int weighted_sum(const int x[], int xNum) {
    int result = 0;
    for (int i = 0; i < xNum; i++) {
        result += x[i] * (i + 1);
    }
    return result;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int weighted_sum(const int x[], int xNum)
{
    if (xNum <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    int i = 0;
    while (xNum - i >= (int)vlmax) {
        vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(x + i), vlmax);

        vuint32m1_t vidx = __riscv_vid_v_u32m1(vlmax);
        vidx = __riscv_vadd_vx_u32m1(vidx, (unsigned)(i + 1), vlmax);

        vint64m2_t vprod = __riscv_vwmulsu_vv_i64m2(vx, vidx, vlmax);
        vacc = __riscv_vadd_vv_i64m2(vacc, vprod, vlmax);

        i += (int)vlmax;
    }

    size_t vl1 = __riscv_vsetvl_e64m1(1);
    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
    long tmp[1];
    __riscv_vse64_v_i64m1(tmp, vred, vl1);
    long long sum = (long long)tmp[0];

    for (; i < xNum; ++i) {
        sum += (long long)x[i] * (long long)(i + 1);
    }
    return (int)sum;
}
