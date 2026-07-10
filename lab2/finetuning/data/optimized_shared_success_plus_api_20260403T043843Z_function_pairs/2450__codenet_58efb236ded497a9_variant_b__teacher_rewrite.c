/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2450
 * Dataset record id: teacher::codenet_58efb236ded497a9_variant_b::grounded_direct_v1
 * sample_id: codenet_58efb236ded497a9_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
void matmul_blocked_biaccumulate(const float *a, const float *b, float *c, int m, int n, int k, int block)
{
    if (a == 0 || b == 0 || c == 0 || m <= 0 || n <= 0 || k <= 0) {
        return;
    }

    if (block <= 0) {
        block = 16;
    }

    for (int i = 0; i < m; ++i) {
        int c_row = i * n;
        for (int j = 0; j < n; ++j) {
            c[c_row + j] = 0.0f;
        }
    }

    for (int ii = 0; ii < m; ii += block) {
        int i_end = (ii + block < m) ? (ii + block) : m;
        for (int jj = 0; jj < n; jj += block) {
            int j_end = (jj + block < n) ? (jj + block) : n;
            for (int kk = 0; kk < k; kk += block) {
                int k_end = (kk + block < k) ? (kk + block) : k;
                for (int i = ii; i < i_end; ++i) {
                    int a_row = i * k;
                    int c_row = i * n;
                    for (int j = jj; j < j_end; ++j) {
                        float vl = 0.0f;
                        float vr = 0.0f;
                        for (int l = kk, r = k_end; l < r;) {
                            vl += a[a_row + l] * b[l * n + j];
                            ++l;
                            if (l < r) {
                                --r;
                                vr += a[a_row + r] * b[r * n + j];
                            }
                        }
                        c[c_row + j] += vl + vr;
                    }
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matmul_blocked_biaccumulate(const float *a, const float *b, float *c, int m, int n, int k, int block)
{
    if (a == 0 || b == 0 || c == 0 || m <= 0 || n <= 0 || k <= 0) {
        return;
    }

    if (block <= 0) {
        block = 16;
    }

    for (int i = 0; i < m; ++i) {
        float *c_row = c + (size_t)i * (size_t)n;
        int j = 0;
        while (j < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
            vfloat32m1_t vz = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            __riscv_vse32_v_f32m1(c_row + j, vz, vl);
            j += (int)vl;
        }
    }

    for (int ii = 0; ii < m; ii += block) {
        int i_end = (ii + block < m) ? (ii + block) : m;
        for (int jj = 0; jj < n; jj += block) {
            int j_end = (jj + block < n) ? (jj + block) : n;
            for (int kk = 0; kk < k; kk += block) {
                int k_end = (kk + block < k) ? (kk + block) : k;
                for (int i = ii; i < i_end; ++i) {
                    int a_row = i * k;
                    int c_row = i * n;
                    for (int j = jj; j < j_end; ) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(j_end - j));
                        vfloat32m1_t vc = __riscv_vle32_v_f32m1(c + c_row + j, vl);
                        vfloat32m1_t vacc_l = __riscv_vfmv_v_f_f32m1(0.0f, vl);
                        vfloat32m1_t vacc_r = __riscv_vfmv_v_f_f32m1(0.0f, vl);

                        int l = kk;
                        int r = k_end;
                        while (l < r) {
                            vfloat32m1_t vb_l = __riscv_vle32_v_f32m1(b + l * n + j, vl);
                            vacc_l = __riscv_vfmacc_vf_f32m1(vacc_l, a[a_row + l], vb_l, vl);
                            ++l;
                            if (l < r) {
                                --r;
                                vfloat32m1_t vb_r = __riscv_vle32_v_f32m1(b + r * n + j, vl);
                                vacc_r = __riscv_vfmacc_vf_f32m1(vacc_r, a[a_row + r], vb_r, vl);
                            }
                        }

                        vc = __riscv_vfadd_vv_f32m1(vc, vacc_l, vl);
                        vc = __riscv_vfadd_vv_f32m1(vc, vacc_r, vl);
                        __riscv_vse32_v_f32m1(c + c_row + j, vc, vl);
                        j += (int)vl;
                    }
                }
            }
        }
    }
}
