/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4908
 * Dataset record id: teacher::codenet_c00f9f846fc29d56_variant_b::grounded_direct_v1
 * sample_id: codenet_c00f9f846fc29d56_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
void neighborhood_prime_mask(const int *matrix, int rows, int cols, int stride, int *mask, int mask_stride) {
    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int sum = 0;
            int rr = r - 1;
            while (rr <= r + 1) {
                if (rr >= 0 && rr < rows) {
                    int cc = c - 1;
                    while (cc <= c + 1) {
                        if (cc >= 0 && cc < cols) {
                            sum += matrix[rr * stride + cc];
                        }
                        cc += 1;
                    }
                }
                rr += 1;
            }

            if (sum < 2) {
                mask[r * mask_stride + c] = 0;
            } else {
                int k = 2;
                int is_prime = 1;
                while ((long long)k * (long long)k <= (long long)sum) {
                    if (sum % k == 0) {
                        is_prime = 0;
                        break;
                    }
                    k += 1;
                }
                mask[r * mask_stride + c] = is_prime;
            }

            c += 1;
        }
        r += 1;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_prime_mask(const int *matrix, int rows, int cols, int stride, int *mask, int mask_stride)
{
    for (int r = 0; r < rows; ++r) {
        const int *row_above = (r > 0) ? (matrix + (r - 1) * stride) : 0;
        const int *row_curr = matrix + r * stride;
        const int *row_below = (r + 1 < rows) ? (matrix + (r + 1) * stride) : 0;
        int *mask_row = mask + r * mask_stride;

        if (cols > 2) {
            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));
                vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

                if (row_above != 0) {
                    vint32m1_t vl0 = __riscv_vle32_v_i32m1(row_above + c - 1, vl);
                    vint32m1_t vm0 = __riscv_vle32_v_i32m1(row_above + c, vl);
                    vint32m1_t vr0 = __riscv_vle32_v_i32m1(row_above + c + 1, vl);
                    vint32m1_t vrow0 = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(vl0, vm0, vl), vr0, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vrow0, vl);
                }

                {
                    vint32m1_t vl1 = __riscv_vle32_v_i32m1(row_curr + c - 1, vl);
                    vint32m1_t vm1 = __riscv_vle32_v_i32m1(row_curr + c, vl);
                    vint32m1_t vr1 = __riscv_vle32_v_i32m1(row_curr + c + 1, vl);
                    vint32m1_t vrow1 = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(vl1, vm1, vl), vr1, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vrow1, vl);
                }

                if (row_below != 0) {
                    vint32m1_t vl2 = __riscv_vle32_v_i32m1(row_below + c - 1, vl);
                    vint32m1_t vm2 = __riscv_vle32_v_i32m1(row_below + c, vl);
                    vint32m1_t vr2 = __riscv_vle32_v_i32m1(row_below + c + 1, vl);
                    vint32m1_t vrow2 = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(vl2, vm2, vl), vr2, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vrow2, vl);
                }

                vbool32_t prime = __riscv_vmsge_vx_i32m1_b32(vsum, 2, vl);

                vbool32_t eq2 = __riscv_vmseq_vx_i32m1_b32(vsum, 2, vl);
                vint32m1_t sum_and1 = __riscv_vand_vx_i32m1(vsum, 1, vl);
                vbool32_t even = __riscv_vmseq_vx_i32m1_b32(sum_and1, 0, vl);
                vbool32_t composite2 = __riscv_vmand_mm_b32(__riscv_vmnot_m_b32(eq2, vl), even, vl);
                prime = __riscv_vmand_mm_b32(prime, __riscv_vmnot_m_b32(composite2, vl), vl);

                vbool32_t eq3 = __riscv_vmseq_vx_i32m1_b32(vsum, 3, vl);
                vint32m1_t rem3 = __riscv_vrem_vx_i32m1(vsum, 3, vl);
                vbool32_t div3 = __riscv_vmseq_vx_i32m1_b32(rem3, 0, vl);
                vbool32_t composite3 = __riscv_vmand_mm_b32(__riscv_vmnot_m_b32(eq3, vl), div3, vl);
                prime = __riscv_vmand_mm_b32(prime, __riscv_vmnot_m_b32(composite3, vl), vl);

                for (int div = 5;; div += 6) {
                    int64_t div_sq_64 = (int64_t)div * (int64_t)div;
                    if (div_sq_64 > 0x7fffffffLL) {
                        break;
                    }
                    int div_sq = (int)div_sq_64;

                    vbool32_t ge_div_sq = __riscv_vmsge_vx_i32m1_b32(vsum, div_sq, vl);
                    vbool32_t need = __riscv_vmand_mm_b32(prime, ge_div_sq, vl);
                    if (__riscv_vcpop_m_b32(need, vl) == 0) {
                        break;
                    }

                    vint32m1_t rem = __riscv_vrem_vx_i32m1(vsum, div, vl);
                    vbool32_t div0 = __riscv_vmseq_vx_i32m1_b32(rem, 0, vl);
                    vbool32_t comp = __riscv_vmand_mm_b32(need, div0, vl);
                    prime = __riscv_vmand_mm_b32(prime, __riscv_vmnot_m_b32(comp, vl), vl);

                    int div2 = div + 2;
                    int64_t div2_sq_64 = (int64_t)div2 * (int64_t)div2;
                    if (div2_sq_64 > 0x7fffffffLL) {
                        continue;
                    }
                    int div2_sq = (int)div2_sq_64;

                    vbool32_t ge_div2_sq = __riscv_vmsge_vx_i32m1_b32(vsum, div2_sq, vl);
                    vbool32_t need2 = __riscv_vmand_mm_b32(prime, ge_div2_sq, vl);

                    vint32m1_t rem2 = __riscv_vrem_vx_i32m1(vsum, div2, vl);
                    vbool32_t div0_2 = __riscv_vmseq_vx_i32m1_b32(rem2, 0, vl);
                    vbool32_t comp2 = __riscv_vmand_mm_b32(need2, div0_2, vl);
                    prime = __riscv_vmand_mm_b32(prime, __riscv_vmnot_m_b32(comp2, vl), vl);
                }

                vint32m1_t vout = __riscv_vmv_v_x_i32m1(0, vl);
                vout = __riscv_vadd_vx_i32m1_m(prime, vout, 1, vl);
                __riscv_vse32_v_i32m1(mask_row + c, vout, vl);
                c += (int)vl;
            }
        }

        if (cols > 0) {
            int c = 0;
            int sum = 0;
            int rr = r - 1;
            while (rr <= r + 1) {
                if (rr >= 0 && rr < rows) {
                    int cc = c - 1;
                    while (cc <= c + 1) {
                        if (cc >= 0 && cc < cols) {
                            sum += matrix[rr * stride + cc];
                        }
                        cc += 1;
                    }
                }
                rr += 1;
            }
            if (sum < 2) {
                mask_row[c] = 0;
            } else {
                int k = 2;
                int is_prime = 1;
                while ((long long)k * (long long)k <= (long long)sum) {
                    if (sum % k == 0) {
                        is_prime = 0;
                        break;
                    }
                    k += 1;
                }
                mask_row[c] = is_prime;
            }
        }

        if (cols > 1) {
            int c = cols - 1;
            int sum = 0;
            int rr = r - 1;
            while (rr <= r + 1) {
                if (rr >= 0 && rr < rows) {
                    int cc = c - 1;
                    while (cc <= c + 1) {
                        if (cc >= 0 && cc < cols) {
                            sum += matrix[rr * stride + cc];
                        }
                        cc += 1;
                    }
                }
                rr += 1;
            }
            if (sum < 2) {
                mask_row[c] = 0;
            } else {
                int k = 2;
                int is_prime = 1;
                while ((long long)k * (long long)k <= (long long)sum) {
                    if (sum % k == 0) {
                        is_prime = 0;
                        break;
                    }
                    k += 1;
                }
                mask_row[c] = is_prime;
            }
        }
    }
}
