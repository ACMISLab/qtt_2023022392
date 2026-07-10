/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5917
 * Dataset record id: teacher::codenet_fc0c20e27ec779b8_simple_seed::grounded_direct_v1
 * sample_id: codenet_fc0c20e27ec779b8_simple_seed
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
double expectedMoves(const float *restrict a, int n) {
    int freq1 = 0;
    int freq2 = 0;
    int freq3 = 0;

    for (int i = 0; i < n; ++i) {
        float x = a[i];
        freq1 += (x == 1.0f);
        freq2 += (x == 2.0f);
        freq3 += (x == 3.0f);
    }

    double denom = (double)(n > 0 ? n : 1);
    return ((double)freq1 + 2.0 * (double)freq2 + 3.0 * (double)freq3) / denom;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double expectedMoves(const float *restrict a, int n)
{
    if (n <= 0) {
        return 0.0;
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t cnt1 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t cnt2 = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t cnt3 = __riscv_vmv_v_x_i32m1(0, vlmax);

    int i = 0;
    int step = (int)vlmax;
    for (; i + step <= n; i += step) {
        vfloat32m1_t vx = __riscv_vle32_v_f32m1(a + i, vlmax);
        vbool32_t m1 = __riscv_vmfeq_vf_f32m1_b32(vx, 1.0f, vlmax);
        vbool32_t m2 = __riscv_vmfeq_vf_f32m1_b32(vx, 2.0f, vlmax);
        vbool32_t m3 = __riscv_vmfeq_vf_f32m1_b32(vx, 3.0f, vlmax);

        cnt1 = __riscv_vadd_vx_i32m1_m(m1, cnt1, 1, vlmax);
        cnt2 = __riscv_vadd_vx_i32m1_m(m2, cnt2, 1, vlmax);
        cnt3 = __riscv_vadd_vx_i32m1_m(m3, cnt3, 1, vlmax);
    }

    vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t red1 = __riscv_vredsum_vs_i32m1_i32m1(cnt1, z, vlmax);
    vint32m1_t red2 = __riscv_vredsum_vs_i32m1_i32m1(cnt2, z, vlmax);
    vint32m1_t red3 = __riscv_vredsum_vs_i32m1_i32m1(cnt3, z, vlmax);

    int32_t tmp[1];
    __riscv_vse32_v_i32m1(tmp, red1, 1);
    int freq1 = (int)tmp[0];
    __riscv_vse32_v_i32m1(tmp, red2, 1);
    int freq2 = (int)tmp[0];
    __riscv_vse32_v_i32m1(tmp, red3, 1);
    int freq3 = (int)tmp[0];

    for (; i < n; ++i) {
        float x = a[i];
        freq1 += (x == 1.0f);
        freq2 += (x == 2.0f);
        freq3 += (x == 3.0f);
    }

    double denom = (double)n;
    return ((double)freq1 + 2.0 * (double)freq2 + 3.0 * (double)freq3) / denom;
}
