/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5158
 * Dataset record id: teacher::codenet_cbeda7e818bfb898_variant_b::grounded_direct_v1
 * sample_id: codenet_cbeda7e818bfb898_variant_b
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
void matrix_power_blocked_neighbor_sum(const double *base, int n, unsigned int exp, double *out) {
    const int max_n = 32;
    double result[32 * 32];
    double tmp[32 * 32];
    double work[32 * 32];
    int i, j, idx;

    if (n <= 0 || n > max_n) {
        return;
    }

    idx = 0;
    while (idx < n * n) {
        result[idx] = 0.0;
        tmp[idx] = base[idx];
        idx++;
    }

    i = 0;
    while (i < n) {
        result[i * n + i] = 1.0;
        i++;
    }

    while (exp > 0U) {
        if ((exp & 1U) != 0U) {
            int bi = 0;
            while (bi < n) {
                int bj = 0;
                while (bj < n) {
                    i = bi;
                    while (i < bi + 4 && i < n) {
                        j = bj;
                        while (j < bj + 4 && j < n) {
                            double sum = 0.0;
                            int k = 0;
                            while (k < n) {
                                sum += result[i * n + k] * tmp[k * n + j];
                                k++;
                            }
                            work[i * n + j] = sum;
                            j++;
                        }
                        i++;
                    }
                    bj += 4;
                }
                bi += 4;
            }

            idx = 0;
            while (idx < n * n) {
                result[idx] = work[idx];
                idx++;
            }
        }

        {
            int bi = 0;
            while (bi < n) {
                int bj = 0;
                while (bj < n) {
                    i = bi;
                    while (i < bi + 4 && i < n) {
                        j = bj;
                        while (j < bj + 4 && j < n) {
                            double sum = 0.0;
                            int k = 0;
                            while (k < n) {
                                sum += tmp[i * n + k] * tmp[k * n + j];
                                k++;
                            }
                            work[i * n + j] = sum;
                            j++;
                        }
                        i++;
                    }
                    bj += 4;
                }
                bi += 4;
            }

            idx = 0;
            while (idx < n * n) {
                tmp[idx] = work[idx];
                idx++;
            }
        }

        exp >>= 1U;
    }

    i = 0;
    while (i < n) {
        j = 0;
        while (j < n) {
            double acc = 0.0;
            int r = i - 1;
            while (r <= i + 1) {
                if (r >= 0 && r < n) {
                    int c = j - 1;
                    while (c <= j + 1) {
                        if (c >= 0 && c < n) {
                            acc += result[r * n + c];
                        }
                        c++;
                    }
                }
                r++;
            }
            out[i * n + j] = acc;
            j++;
        }
        i++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_power_blocked_neighbor_sum(const double *base, int n, unsigned int exp, double *out)
{
    const int max_n = 32;
    double result[32 * 32];
    double tmp[32 * 32];
    double work[32 * 32];
    int i, j, idx;
    int nn;

    if (n <= 0 || n > max_n) {
        return;
    }

    nn = n * n;
    for (idx = 0; idx < nn; ++idx) {
        result[idx] = 0.0;
        tmp[idx] = base[idx];
    }
    for (i = 0; i < n; ++i) {
        result[i * n + i] = 1.0;
    }

    while (exp > 0U) {
        if ((exp & 1U) != 0U) {
            for (i = 0; i < n; ++i) {
                for (j = 0; j < n;) {
                    size_t vl = __riscv_vsetvl_e64m1((size_t)(n - j));
                    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vl);

                    for (int k = 0; k < n; ++k) {
                        double a = result[i * n + k];
                        vfloat64m1_t vb = __riscv_vle64_v_f64m1(tmp + k * n + j, vl);
                        vacc = __riscv_vfmacc_vf_f64m1(vacc, a, vb, vl);
                    }

                    __riscv_vse64_v_f64m1(work + i * n + j, vacc, vl);
                    j += (int)vl;
                }
            }

            for (idx = 0; idx < nn; ++idx) {
                result[idx] = work[idx];
            }
        }

        for (i = 0; i < n; ++i) {
            for (j = 0; j < n;) {
                size_t vl = __riscv_vsetvl_e64m1((size_t)(n - j));
                vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vl);

                for (int k = 0; k < n; ++k) {
                    double a = tmp[i * n + k];
                    vfloat64m1_t vb = __riscv_vle64_v_f64m1(tmp + k * n + j, vl);
                    vacc = __riscv_vfmacc_vf_f64m1(vacc, a, vb, vl);
                }

                __riscv_vse64_v_f64m1(work + i * n + j, vacc, vl);
                j += (int)vl;
            }
        }

        for (idx = 0; idx < nn; ++idx) {
            tmp[idx] = work[idx];
        }

        exp >>= 1U;
    }

    for (i = 0; i < n; ++i) {
        for (j = 0; j < n; ++j) {
            double acc = 0.0;
            int r, c;
            for (r = i - 1; r <= i + 1; ++r) {
                if (r >= 0 && r < n) {
                    for (c = j - 1; c <= j + 1; ++c) {
                        if (c >= 0 && c < n) {
                            acc += result[r * n + c];
                        }
                    }
                }
            }
            out[i * n + j] = acc;
        }
    }
}
