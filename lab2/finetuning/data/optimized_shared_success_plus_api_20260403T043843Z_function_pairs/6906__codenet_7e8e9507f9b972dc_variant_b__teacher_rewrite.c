/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6906
 * Dataset record id: teacher::codenet_7e8e9507f9b972dc_variant_b::grounded_direct_v1
 * sample_id: codenet_7e8e9507f9b972dc_variant_b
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
int mark_prime_neighbor_sums(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride)
{
    int prime_cells = 0;
    if (!src || !dst || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
            int r_begin = (r > 0) ? (r - 1) : r;
            int r_end = (r + 1 < rows) ? (r + 1) : r;
            int c_begin = (c > 0) ? (c - 1) : c;
            int c_end = (c + 1 < cols) ? (c + 1) : c;

            for (int rr = r_begin; rr <= r_end; ++rr) {
                for (int cc = c_begin; cc <= c_end; ++cc) {
                    if (rr == r && cc == c) {
                        continue;
                    }
                    sum += src[rr * src_stride + cc];
                }
            }

            int is_prime = 1;
            if (sum < 2) {
                is_prime = 0;
            } else if ((sum & 1) == 0) {
                is_prime = (sum == 2);
            } else {
                for (int d = 3; d <= sum / d; d += 2) {
                    if (sum % d == 0) {
                        is_prime = 0;
                        break;
                    }
                }
            }

            dst[r * dst_stride + c] = is_prime;
            prime_cells += is_prime;
        }
    }

    return prime_cells;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_prime_neighbor_sums(const int *src, int rows, int cols, int src_stride, int *dst, int dst_stride)
{
    int prime_cells = 0;
    if (!src || !dst || rows <= 0 || cols <= 0 || src_stride < cols || dst_stride < cols) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    vint32m1_t vcnt = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int r = 0; r < rows; ++r) {
        int *dst_row = dst + (ptrdiff_t)r * (ptrdiff_t)dst_stride;

        if (r <= 0 || r >= rows - 1 || cols <= 2) {
            for (int c = 0; c < cols; ++c) {
                int sum = 0;
                int r_begin = (r > 0) ? (r - 1) : r;
                int r_end = (r + 1 < rows) ? (r + 1) : r;
                int c_begin = (c > 0) ? (c - 1) : c;
                int c_end = (c + 1 < cols) ? (c + 1) : c;

                for (int rr = r_begin; rr <= r_end; ++rr) {
                    for (int cc = c_begin; cc <= c_end; ++cc) {
                        if (rr == r && cc == c) {
                            continue;
                        }
                        sum += src[(ptrdiff_t)rr * (ptrdiff_t)src_stride + cc];
                    }
                }

                int is_prime = 1;
                if (sum < 2) {
                    is_prime = 0;
                } else if ((sum & 1) == 0) {
                    is_prime = (sum == 2);
                } else {
                    for (int d = 3; d <= sum / d; d += 2) {
                        if (sum % d == 0) {
                            is_prime = 0;
                            break;
                        }
                    }
                }

                dst_row[c] = is_prime;
                prime_cells += is_prime;
            }
            continue;
        }

        const int *row_up = src + (ptrdiff_t)(r - 1) * (ptrdiff_t)src_stride;
        const int *row_mid = src + (ptrdiff_t)r * (ptrdiff_t)src_stride;
        const int *row_dn = src + (ptrdiff_t)(r + 1) * (ptrdiff_t)src_stride;

        {
            int c = 0;
            int sum = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                for (int cc = 0; cc <= (cols > 1 ? 1 : 0); ++cc) {
                    if (rr == r && cc == c) {
                        continue;
                    }
                    sum += src[(ptrdiff_t)rr * (ptrdiff_t)src_stride + cc];
                }
            }
            int is_prime = 1;
            if (sum < 2) {
                is_prime = 0;
            } else if ((sum & 1) == 0) {
                is_prime = (sum == 2);
            } else {
                for (int d = 3; d <= sum / d; d += 2) {
                    if (sum % d == 0) {
                        is_prime = 0;
                        break;
                    }
                }
            }
            dst_row[c] = is_prime;
            prime_cells += is_prime;
        }

        for (int c = 1; c < cols - 1;) {
            const size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            const vint32m1_t up_l = __riscv_vle32_v_i32m1((const int32_t *)(row_up + c - 1), vl);
            const vint32m1_t up_m = __riscv_vle32_v_i32m1((const int32_t *)(row_up + c), vl);
            const vint32m1_t up_r = __riscv_vle32_v_i32m1((const int32_t *)(row_up + c + 1), vl);
            const vint32m1_t md_l = __riscv_vle32_v_i32m1((const int32_t *)(row_mid + c - 1), vl);
            const vint32m1_t md_r = __riscv_vle32_v_i32m1((const int32_t *)(row_mid + c + 1), vl);
            const vint32m1_t dn_l = __riscv_vle32_v_i32m1((const int32_t *)(row_dn + c - 1), vl);
            const vint32m1_t dn_m = __riscv_vle32_v_i32m1((const int32_t *)(row_dn + c), vl);
            const vint32m1_t dn_r = __riscv_vle32_v_i32m1((const int32_t *)(row_dn + c + 1), vl);

            vint32m1_t sum_v = __riscv_vadd_vv_i32m1(up_l, up_m, vl);
            sum_v = __riscv_vadd_vv_i32m1(sum_v, up_r, vl);
            sum_v = __riscv_vadd_vv_i32m1(sum_v, md_l, vl);
            sum_v = __riscv_vadd_vv_i32m1(sum_v, md_r, vl);
            sum_v = __riscv_vadd_vv_i32m1(sum_v, dn_l, vl);
            sum_v = __riscv_vadd_vv_i32m1(sum_v, dn_m, vl);
            sum_v = __riscv_vadd_vv_i32m1(sum_v, dn_r, vl);

            const vbool32_t m_eq2 = __riscv_vmseq_vx_i32m1_b32(sum_v, 2, vl);
            const vbool32_t m_gt2 = __riscv_vmsgt_vx_i32m1_b32(sum_v, 2, vl);
            const vint32m1_t vlsb = __riscv_vand_vx_i32m1(sum_v, 1, vl);
            const vbool32_t m_odd = __riscv_vmseq_vx_i32m1_b32(vlsb, 1, vl);

            vbool32_t m_work = __riscv_vmand_mm_b32(m_gt2, m_odd, vl);
            for (int d = 3;; d += 2) {
                const int dd = d * d;
                const vbool32_t m_ge_dd = __riscv_vmsge_vx_i32m1_b32(sum_v, dd, vl);
                const vbool32_t m_need = __riscv_vmand_mm_b32(m_work, m_ge_dd, vl);
                if (__riscv_vcpop_m_b32(m_need, vl) == 0) {
                    break;
                }

                const vint32m1_t vrem = __riscv_vrem_vx_i32m1(sum_v, d, vl);
                const vbool32_t m_div0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
                const vbool32_t m_div = __riscv_vmand_mm_b32(m_div0, m_need, vl);
                const vbool32_t m_not_div = __riscv_vmnot_m_b32(m_div, vl);
                m_work = __riscv_vmand_mm_b32(m_work, m_not_div, vl);
            }

            const vbool32_t m_prime = __riscv_vmor_mm_b32(m_eq2, m_work, vl);

            const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            const vint32m1_t vout = __riscv_vmerge_vxm_i32m1(vzero, 1, m_prime, vl);
            __riscv_vse32_v_i32m1((int32_t *)(dst_row + c), vout, vl);

            vcnt = __riscv_vadd_vx_i32m1_m(m_prime, vcnt, 1, vl);

            c += (int)vl;
        }

        {
            int c = cols - 1;
            int sum = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                for (int cc = (cols > 1 ? cols - 2 : 0); cc <= cols - 1; ++cc) {
                    if (rr == r && cc == c) {
                        continue;
                    }
                    sum += src[(ptrdiff_t)rr * (ptrdiff_t)src_stride + cc];
                }
            }
            int is_prime = 1;
            if (sum < 2) {
                is_prime = 0;
            } else if ((sum & 1) == 0) {
                is_prime = (sum == 2);
            } else {
                for (int d = 3; d <= sum / d; d += 2) {
                    if (sum % d == 0) {
                        is_prime = 0;
                        break;
                    }
                }
            }
            dst_row[c] = is_prime;
            prime_cells += is_prime;
        }
    }

    const vint32m1_t vzero_init = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t vtot = __riscv_vredsum_vs_i32m1_i32m1(vcnt, vzero_init, vlmax);
    prime_cells += __riscv_vmv_x_s_i32m1_i32(vtot);
    return prime_cells;
}
