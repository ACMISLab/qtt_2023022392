/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1194
 * Dataset record id: teacher::codenet_2a9d48c8fbea2a5d_simple_seed::grounded_direct_v1
 * sample_id: codenet_2a9d48c8fbea2a5d_simple_seed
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
int rvv_seed_perfect_distance_flag_f32(const float *restrict vect, int n, int d, int i, float *restrict out)
{
    if (!vect || !out || n <= 0 || d <= 0 || i < 0 || i >= n) return 0;

    for (int j = 0; j <= i && j < n; ++j) out[j] = 0.0f;

    int count = 0;
    for (int j = i + 1; j < n; ++j)
    {
        float sq = 0.0f;
        const int base_i = i * d;
        const int base_j = j * d;

        for (int k = 0; k < d; ++k)
        {
            float diff = vect[base_i + k] - vect[base_j + k];
            sq += diff * diff;
        }

        float squareR = sqrtf(sq * 1.0f);
        int is_int = (squareR == (float)((int)squareR));
        out[j] = (float)is_int;
        count += is_int;
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int rvv_seed_perfect_distance_flag_f32(const float *restrict vect, int n, int d, int i, float *restrict out)
{
    if (!vect || !out || n <= 0 || d <= 0 || i < 0 || i >= n) return 0;
float sqrtf(float);

    const int zero_end = i;
    for (int j = 0; j <= zero_end;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(zero_end - j + 1));
        vfloat32m1_t vz = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        __riscv_vse32_v_f32m1(out + j, vz, vl);
        j += (int)vl;
    }

    const int base_i = i * d;
    const float *const vect_i = vect + base_i;
    int count = 0;

    for (int j = i + 1; j < n; ++j) {
        const int base_j = j * d;
        const float *const vect_j = vect + base_j;

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)d);
        vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

        for (int k = 0; k < d;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(d - k));
            vfloat32m1_t va = __riscv_vle32_v_f32m1(vect_i + k, vl);
            vfloat32m1_t vb = __riscv_vle32_v_f32m1(vect_j + k, vl);
            vfloat32m1_t vdiff = __riscv_vfsub_vv_f32m1(va, vb, vl);
            vacc = __riscv_vfmacc_vv_f32m1(vacc, vdiff, vdiff, vl);
            k += (int)vl;
        }

        vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
        vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vlmax);
        float sq = __riscv_vfmv_f_s_f32m1_f32(vred);

        float squareR = sqrtf(sq * 1.0f);
        int is_int = (squareR == (float)((int)squareR));
        out[j] = (float)is_int;
        count += is_int;
    }

    return count;
}
