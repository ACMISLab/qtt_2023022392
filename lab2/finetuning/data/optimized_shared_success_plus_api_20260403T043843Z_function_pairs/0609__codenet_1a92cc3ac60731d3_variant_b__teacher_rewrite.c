/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0609
 * Dataset record id: teacher::codenet_1a92cc3ac60731d3_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1a92cc3ac60731d3_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
void blocked_matmul_scalar(const float *a, const float *b, float *c, int m, int n, int k, int block)
{
    if (m <= 0 || n <= 0 || k <= 0 || block <= 0) {
        return;
    }

    int idx = 0;
    int total = m * n;
    while (idx < total) {
        c[idx] = 0.0f;
        idx++;
    }

    int i0 = 0;
    while (i0 < m) {
        int i_end = i0 + block;
        if (i_end > m) {
            i_end = m;
        }

        int p0 = 0;
        while (p0 < k) {
            int p_end = p0 + block;
            if (p_end > k) {
                p_end = k;
            }

            int j0 = 0;
            while (j0 < n) {
                int j_end = j0 + block;
                if (j_end > n) {
                    j_end = n;
                }

                int i = i0;
                while (i < i_end) {
                    int p = p0;
                    while (p < p_end) {
                        float a_ip = a[i * k + p];
                        int j = j0;
                        while (j < j_end) {
                            c[i * n + j] += a_ip * b[p * n + j];
                            j++;
                        }
                        p++;
                    }
                    i++;
                }

                j0 += block;
            }

            p0 += block;
        }

        i0 += block;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void blocked_matmul_scalar(const float *a, const float *b, float *c, int m, int n, int k, int block)
{
    if (m <= 0 || n <= 0 || k <= 0 || block <= 0) {
        return;
    }

    {
        int idx = 0;
        int total = m * n;
        while (idx < total) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - idx));
            vfloat32m1_t vz = __riscv_vfmv_v_f_f32m1(0.0f, vl);
            __riscv_vse32_v_f32m1(c + idx, vz, vl);
            idx += (int)vl;
        }
    }

    int i0 = 0;
    while (i0 < m) {
        int i_end = i0 + block;
        if (i_end > m) {
            i_end = m;
        }

        int p0 = 0;
        while (p0 < k) {
            int p_end = p0 + block;
            if (p_end > k) {
                p_end = k;
            }

            int j0 = 0;
            while (j0 < n) {
                int j_end = j0 + block;
                if (j_end > n) {
                    j_end = n;
                }

                int i = i0;
                while (i < i_end) {
                    const float *arow = a + (size_t)i * (size_t)k;
                    float *crow_base = c + (size_t)i * (size_t)n;
                    int p = p0;
                    while (p < p_end) {
                        float a_ip = arow[p];
                        int j = j0;
                        while (j < j_end) {
                            size_t vl = __riscv_vsetvl_e32m1((size_t)(j_end - j));
                            const float *bptr = b + (size_t)p * (size_t)n + (size_t)j;
                            float *cptr = crow_base + j;
                            vfloat32m1_t vb = __riscv_vle32_v_f32m1(bptr, vl);
                            vfloat32m1_t vc = __riscv_vle32_v_f32m1(cptr, vl);
                            vc = __riscv_vfmacc_vf_f32m1(vc, a_ip, vb, vl);
                            __riscv_vse32_v_f32m1(cptr, vc, vl);
                            j += (int)vl;
                        }
                        p++;
                    }
                    i++;
                }

                j0 += block;
            }

            p0 += block;
        }

        i0 += block;
    }
}
