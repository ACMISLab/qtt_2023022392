/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4210
 * Dataset record id: teacher::codenet_a1877895108489c6_variant_b::grounded_direct_v1
 * sample_id: codenet_a1877895108489c6_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
void compute_prime_neighborhood_map(const int *input, int rows, int cols, int *output) {
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int acc = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                const int *row_ptr = input + rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    int n = row_ptr[cc];
                    int is_prime = (n > 1);
                    if (is_prime) {
                        int factor_cnt = 0;
                        for (int d = 1; d <= n / d; ++d) {
                            if (n % d == 0) {
                                factor_cnt += (d == n / d) ? 1 : 2;
                                if (factor_cnt > 2) {
                                    break;
                                }
                            }
                        }
                        is_prime = (factor_cnt == 2);
                    }
                    acc += is_prime;
                }
            }
            output[r * cols + c] = acc;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compute_prime_neighborhood_map(const int *input, int rows, int cols, int *output)
{
    for (int r = 0; r < rows; ++r) {
        if (r == 0 || r == rows - 1 || cols < 3) {
            for (int c = 0; c < cols; ++c) {
                int acc = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    const int *row_ptr = input + rr * cols;
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        int n = row_ptr[cc];
                        int is_prime = (n > 1);
                        if (is_prime) {
                            int factor_cnt = 0;
                            for (int d = 1; d <= n / d; ++d) {
                                if (n % d == 0) {
                                    factor_cnt += (d == n / d) ? 1 : 2;
                                    if (factor_cnt > 2) {
                                        break;
                                    }
                                }
                            }
                            is_prime = (factor_cnt == 2);
                        }
                        acc += is_prime;
                    }
                }
                output[r * cols + c] = acc;
            }
            continue;
        }

        {
            int c = 0;
            int acc = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                const int *row_ptr = input + rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    int n = row_ptr[cc];
                    int is_prime = (n > 1);
                    if (is_prime) {
                        int factor_cnt = 0;
                        for (int d = 1; d <= n / d; ++d) {
                            if (n % d == 0) {
                                factor_cnt += (d == n / d) ? 1 : 2;
                                if (factor_cnt > 2) {
                                    break;
                                }
                            }
                        }
                        is_prime = (factor_cnt == 2);
                    }
                    acc += is_prime;
                }
            }
            output[r * cols + c] = acc;
        }

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));
            vint32m1_t accv = __riscv_vmv_v_x_i32m1(0, vl);

            for (int dr = -1; dr <= 1; ++dr) {
                const int *row_ptr = input + (r + dr) * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    const int *src = row_ptr + c + dc;
                    vint32m1_t nv = __riscv_vle32_v_i32m1(src, vl);

                    vbool32_t mask_gt1 = __riscv_vmsgt_vx_i32m1_b32(nv, 1, vl);
                    vbool32_t mask_prime = mask_gt1;

                    for (int d = 2;; ++d) {
                        vint32m1_t vdiv = __riscv_vdiv_vx_i32m1(nv, d, vl);
                        vbool32_t mask_bound = __riscv_vmsge_vx_i32m1_b32(vdiv, d, vl);
                        vbool32_t mask_need = __riscv_vmand_mm_b32(mask_prime, mask_bound, vl);
                        if (__riscv_vcpop_m_b32(mask_need, vl) == 0) {
                            break;
                        }

                        vint32m1_t vmod = __riscv_vrem_vx_i32m1(nv, d, vl);
                        vbool32_t mask_div0 = __riscv_vmseq_vx_i32m1_b32(vmod, 0, vl);
                        vbool32_t mask_div = __riscv_vmand_mm_b32(mask_need, mask_div0, vl);
                        mask_prime = __riscv_vmand_mm_b32(mask_prime, __riscv_vmnot_m_b32(mask_div, vl), vl);
                    }

                    vint32m1_t pv = __riscv_vmv_v_x_i32m1(0, vl);
                    pv = __riscv_vmerge_vxm_i32m1(pv, 1, mask_prime, vl);
                    accv = __riscv_vadd_vv_i32m1(accv, pv, vl);
                }
            }

            __riscv_vse32_v_i32m1(output + r * cols + c, accv, vl);
            c += (int)vl;
        }

        {
            int c_last = cols - 1;
            int acc = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                const int *row_ptr = input + rr * cols;
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c_last + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    int n = row_ptr[cc];
                    int is_prime = (n > 1);
                    if (is_prime) {
                        int factor_cnt = 0;
                        for (int d = 1; d <= n / d; ++d) {
                            if (n % d == 0) {
                                factor_cnt += (d == n / d) ? 1 : 2;
                                if (factor_cnt > 2) {
                                    break;
                                }
                            }
                        }
                        is_prime = (factor_cnt == 2);
                    }
                    acc += is_prime;
                }
            }
            output[r * cols + c_last] = acc;
        }
    }
}
