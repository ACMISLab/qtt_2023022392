/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2628
 * Dataset record id: teacher::codenet_5fc2998c386b5fec_simple_seed::grounded_direct_v1
 * sample_id: codenet_5fc2998c386b5fec_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: vec1d_fp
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
double rvv_seed_count_and_go_fp_v1(const float *restrict a, int N,
                                  int *restrict dp, int dp_len,
                                  double (*go)(int, int, int)) {
    int x = 0, y = 0, z = 0;

    for (int i = 1; i <= N; ++i) {
        float v = a[i];
        int is1 = (v == 1.0f);
        int is2 = (v == 2.0f);
        x += is1;
        y += is2;
        z += (1 - (is1 | is2));
    }

    for (int i = 0; i < dp_len; ++i) dp[i] = -1;

    return go ? go(x, y, z) : 0.0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double rvv_seed_count_and_go_fp_v1(const float *restrict a, int N, int *restrict dp, int dp_len, double (*go)(int, int, int))
{
    int x = 0, y = 0, z = 0;

    if (N > 0) {
        const size_t vlmax = __riscv_vsetvl_e32m1((size_t)N);
        vint32m1_t acc1 = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t acc2 = __riscv_vmv_v_x_i32m1(0, vlmax);

        int i = 1;
        while (i <= N) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(N - i + 1));
            vfloat32m1_t v = __riscv_vle32_v_f32m1(a + i, vl);
            vbool32_t m1 = __riscv_vmfeq_vf_f32m1_b32(v, 1.0f, vl);
            vbool32_t m2 = __riscv_vmfeq_vf_f32m1_b32(v, 2.0f, vl);
            acc1 = __riscv_vadd_vx_i32m1_m(m1, acc1, 1, vl);
            acc2 = __riscv_vadd_vx_i32m1_m(m2, acc2, 1, vl);
            i += (int)vl;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t sum1v = __riscv_vredsum_vs_i32m1_i32m1(acc1, vzero, vlmax);
        vint32m1_t sum2v = __riscv_vredsum_vs_i32m1_i32m1(acc2, vzero, vlmax);
        x = __riscv_vmv_x_s_i32m1_i32(sum1v);
        y = __riscv_vmv_x_s_i32m1_i32(sum2v);
        z = N - x - y;
    }

    int j = 0;
    while (j < dp_len) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(dp_len - j));
        vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
        __riscv_vse32_v_i32m1(dp + j, vneg1, vl);
        j += (int)vl;
    }

    return go ? go(x, y, z) : 0.0;
}
