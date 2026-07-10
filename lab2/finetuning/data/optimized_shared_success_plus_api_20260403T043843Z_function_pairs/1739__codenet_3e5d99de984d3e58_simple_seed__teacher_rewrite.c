/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1739
 * Dataset record id: teacher::codenet_3e5d99de984d3e58_simple_seed::grounded_direct_v1
 * sample_id: codenet_3e5d99de984d3e58_simple_seed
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
long long simple_seed_range_score(int *b, int l, int c) {
    b[0] += (l - c);
    long long int MAX = 0;
    long long int MIN = 0;
    for (int i = 0; i < 10; i++) {
        long long int cnt = b[i];
        MAX += cnt * (9 - i);
        MIN += cnt * i;
    }
    return MAX - MIN;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long simple_seed_range_score(int *b, int l, int c)
{
    b[0] += (l - c);

    static const int32_t weights[10] = {9, 7, 5, 3, 1, -1, -3, -5, -7, -9};

    const size_t n = 10;
    const size_t vlmax = __riscv_vsetvl_e32m1(n);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
    for (size_t i = 0; i < n; i += vlmax) {
        const size_t rem = n - i;
        const vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);
        const vint32m1_t b_v = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(b + i), vlmax);
        const vint32m1_t w_v = __riscv_vle32_v_i32m1_m(m, (const int32_t *)(weights + i), vlmax);
        vacc = __riscv_vwmacc_vv_i64m2_m(m, vacc, b_v, w_v, vlmax);
    }

    __riscv_vsetvl_e64m2(vlmax);
    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
    return (long long)__riscv_vmv_x_s_i64m1_i64(vsum);
}
