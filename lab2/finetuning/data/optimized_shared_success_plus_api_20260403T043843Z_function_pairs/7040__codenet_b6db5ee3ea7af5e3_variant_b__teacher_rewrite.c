/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7040
 * Dataset record id: teacher::codenet_b6db5ee3ea7af5e3_variant_b::grounded_direct_v1
 * sample_id: codenet_b6db5ee3ea7af5e3_variant_b
 * split: val
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int prime_neighborhood_accumulate(const int *matrix, int rows, int cols, int stride, int *out, int out_stride)
{
    int total = 0;
    if (!matrix || !out || rows <= 0 || cols <= 0 || stride < cols || out_stride < cols)
        return 0;

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int local_sum = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows)
                    continue;

                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= cols)
                        continue;

                    int v = matrix[nr * stride + nc];
                    if (v < 2)
                        continue;

                    int is_prime = 1;
                    for (int d = 2; (long long)d * (long long)d <= (long long)v; ++d) {
                        if (v % d == 0) {
                            is_prime = 0;
                            break;
                        }
                    }

                    if (is_prime)
                        local_sum += v;
                }
            }

            out[r * out_stride + c] = local_sum;
            total += local_sum;
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prime_neighborhood_accumulate(const int *matrix, int rows, int cols, int stride, int *out, int out_stride)
{
    int total_scalar = 0;
    if (!matrix || !out || rows <= 0 || cols <= 0 || stride < cols || out_stride < cols) {
        return 0;
    }

    if (rows <= 2 || cols <= 2) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int local_sum = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int nr = r + dr;
                    if ((unsigned)nr >= (unsigned)rows) {
                        continue;
                    }
                    for (int dc = -1; dc <= 1; ++dc) {
                        int nc = c + dc;
                        if ((unsigned)nc >= (unsigned)cols) {
                            continue;
                        }
                        int v = matrix[nr * stride + nc];
                        if (v < 2) {
                            continue;
                        }
                        int is_prime = 1;
                        for (int d = 2; (long long)d * (long long)d <= (long long)v; ++d) {
                            if (v % d == 0) {
                                is_prime = 0;
                                break;
                            }
                        }
                        if (is_prime) {
                            local_sum += v;
                        }
                    }
                }
                out[r * out_stride + c] = local_sum;
                total_scalar += local_sum;
            }
        }
        return total_scalar;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)(cols - 2));
    vint32m1_t vtotal = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int r = 0; r < rows; ++r) {
        if (r == 0 || r == rows - 1) {
            for (int c = 0; c < cols; ++c) {
                int local_sum = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int nr = r + dr;
                    if ((unsigned)nr >= (unsigned)rows) {
                        continue;
                    }
                    for (int dc = -1; dc <= 1; ++dc) {
                        int nc = c + dc;
                        if ((unsigned)nc >= (unsigned)cols) {
                            continue;
                        }
                        int v = matrix[nr * stride + nc];
                        if (v < 2) {
                            continue;
                        }
                        int is_prime = 1;
                        for (int d = 2; (long long)d * (long long)d <= (long long)v; ++d) {
                            if (v % d == 0) {
                                is_prime = 0;
                                break;
                            }
                        }
                        if (is_prime) {
                            local_sum += v;
                        }
                    }
                }
                out[r * out_stride + c] = local_sum;
                total_scalar += local_sum;
            }
            continue;
        }

        {
            int c = 0;
            int local_sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if ((unsigned)nr >= (unsigned)rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if ((unsigned)nc >= (unsigned)cols) {
                        continue;
                    }
                    int v = matrix[nr * stride + nc];
                    if (v < 2) {
                        continue;
                    }
                    int is_prime = 1;
                    for (int d = 2; (long long)d * (long long)d <= (long long)v; ++d) {
                        if (v % d == 0) {
                            is_prime = 0;
                            break;
                        }
                    }
                    if (is_prime) {
                        local_sum += v;
                    }
                }
            }
            out[r * out_stride + c] = local_sum;
            total_scalar += local_sum;
        }

        for (int c = 1; c < cols - 1; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);

            for (int dr = -1; dr <= 1; ++dr) {
                const int *row_ptr = matrix + (r + dr) * stride;
                for (int dc = -1; dc <= 1; ++dc) {
                    const int *base = row_ptr + c + dc;
                    vint32m1_t vvals = __riscv_vle32_v_i32m1((const int32_t *)base, vl);

                    vbool32_t m_prime = __riscv_vmnot_m_b32(__riscv_vmslt_vx_i32m1_b32(vvals, 2, vl), vl);

                    for (int d = 2; ; ++d) {
                        int d2 = d * d;
                        vbool32_t m_cont = __riscv_vmnot_m_b32(__riscv_vmslt_vx_i32m1_b32(vvals, d2, vl), vl);
                        vbool32_t m_iter = __riscv_vmand_mm_b32(m_prime, m_cont, vl);
                        if (__riscv_vcpop_m_b32(m_iter, vl) == 0) {
                            break;
                        }
                        vint32m1_t vrem = __riscv_vrem_vx_i32m1(vvals, d, vl);
                        vbool32_t m_div = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
                        vbool32_t m_comp = __riscv_vmand_mm_b32(m_iter, m_div, vl);
                        m_prime = __riscv_vmand_mm_b32(m_prime, __riscv_vmnot_m_b32(m_comp, vl), vl);
                    }

                    vacc = __riscv_vadd_vv_i32m1_m(m_prime, vacc, vvals, vl);
                }
            }

            __riscv_vse32_v_i32m1((int32_t *)(out + r * out_stride + c), vacc, vl);
            vtotal = __riscv_vadd_vv_i32m1(vtotal, vacc, vl);
            c += (int)vl;
        }

        {
            int c = cols - 1;
            int local_sum = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if ((unsigned)nr >= (unsigned)rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if ((unsigned)nc >= (unsigned)cols) {
                        continue;
                    }
                    int v = matrix[nr * stride + nc];
                    if (v < 2) {
                        continue;
                    }
                    int is_prime = 1;
                    for (int d = 2; (long long)d * (long long)d <= (long long)v; ++d) {
                        if (v % d == 0) {
                            is_prime = 0;
                            break;
                        }
                    }
                    if (is_prime) {
                        local_sum += v;
                    }
                }
            }
            out[r * out_stride + c] = local_sum;
            total_scalar += local_sum;
        }
    }

    (void)__riscv_vsetvl_e32m1(vlmax);
    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vtotal, vinit, vlmax);
    int total_vec = __riscv_vmv_x_s_i32m1_i32(vred);
    return total_scalar + total_vec;
}
