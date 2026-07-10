/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4990
 * Dataset record id: teacher::codenet_c3766f6746a84404_variant_b::grounded_direct_v1
 * sample_id: codenet_c3766f6746a84404_variant_b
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
int count_prime_neighborhoods(const int *grid, int rows, int cols, int stride, int min_neighbor_sum) {
    if (grid == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    int count = 0;
    for (int r = 0; r < rows; ++r) {
        const int *row_ptr = grid + r * stride;
        for (int c = 0; c < cols; ++c) {
            int v = row_ptr[c];
            if (v < 2) {
                continue;
            }

            int is_prime = 1;
            for (int d = 2; (long long)d * d <= (long long)v; ++d) {
                if (v % d == 0) {
                    is_prime = 0;
                    break;
                }
            }
            if (!is_prime) {
                continue;
            }

            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;

            int neighbor_sum = 0;
            for (int nr = r0; nr <= r1; ++nr) {
                const int *nrow = grid + nr * stride;
                for (int nc = c0; nc <= c1; ++nc) {
                    neighbor_sum += nrow[nc];
                }
            }

            if (neighbor_sum >= min_neighbor_sum) {
                ++count;
            }
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_prime_neighborhoods(const int *grid, int rows, int cols, int stride, int min_neighbor_sum)
{
    if (grid == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    size_t vl_step = __riscv_vsetvl_e32m1((size_t)cols);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl_step);

    for (int r = 0; r < rows; ++r) {
        const int *row_ptr = grid + (ptrdiff_t)r * (ptrdiff_t)stride;
        const int *row_up = (r > 0) ? (row_ptr - stride) : 0;
        const int *row_dn = (r + 1 < rows) ? (row_ptr + stride) : 0;

        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

            const vint32m1_t vmid = __riscv_vle32_v_i32m1(row_ptr + c, vl);

            const vint32m1_t vup = row_up ? __riscv_vle32_v_i32m1(row_up + c, vl) : vzero;
            const vint32m1_t vdn = row_dn ? __riscv_vle32_v_i32m1(row_dn + c, vl) : vzero;

            const int left_mid = (c > 0) ? row_ptr[c - 1] : 0;
            const int right_mid = (c + (int)vl < cols) ? row_ptr[c + (int)vl] : 0;
            const int left_up = (row_up && c > 0) ? row_up[c - 1] : 0;
            const int right_up = (row_up && c + (int)vl < cols) ? row_up[c + (int)vl] : 0;
            const int left_dn = (row_dn && c > 0) ? row_dn[c - 1] : 0;
            const int right_dn = (row_dn && c + (int)vl < cols) ? row_dn[c + (int)vl] : 0;

            const vint32m1_t mid_l = __riscv_vslide1up_vx_i32m1(vmid, left_mid, vl);
            const vint32m1_t mid_r = __riscv_vslide1down_vx_i32m1(vmid, right_mid, vl);
            const vint32m1_t up_l = __riscv_vslide1up_vx_i32m1(vup, left_up, vl);
            const vint32m1_t up_r = __riscv_vslide1down_vx_i32m1(vup, right_up, vl);
            const vint32m1_t dn_l = __riscv_vslide1up_vx_i32m1(vdn, left_dn, vl);
            const vint32m1_t dn_r = __riscv_vslide1down_vx_i32m1(vdn, right_dn, vl);

            vint32m1_t nsum = __riscv_vadd_vv_i32m1(mid_l, vmid, vl);
            nsum = __riscv_vadd_vv_i32m1(nsum, mid_r, vl);
            nsum = __riscv_vadd_vv_i32m1(nsum, up_l, vl);
            nsum = __riscv_vadd_vv_i32m1(nsum, vup, vl);
            nsum = __riscv_vadd_vv_i32m1(nsum, up_r, vl);
            nsum = __riscv_vadd_vv_i32m1(nsum, dn_l, vl);
            nsum = __riscv_vadd_vv_i32m1(nsum, vdn, vl);
            nsum = __riscv_vadd_vv_i32m1(nsum, dn_r, vl);

            vbool32_t m_sum = __riscv_vmsge_vx_i32m1_b32(nsum, min_neighbor_sum, vl);
            vbool32_t m_prime = __riscv_vmand_mm_b32(m_sum, __riscv_vmsgt_vx_i32m1_b32(vmid, 1, vl), vl);

            if (__riscv_vcpop_m_b32(m_prime, vl)) {
                {
                    vbool32_t m_need =
                        __riscv_vmand_mm_b32(m_prime, __riscv_vmsge_vx_i32m1_b32(vmid, 4, vl), vl);
                    if (__riscv_vcpop_m_b32(m_need, vl)) {
                        vint32m1_t rem = __riscv_vrem_vx_i32m1_m(m_need, vmid, 2, vl);
                        vbool32_t m_div = __riscv_vmseq_vx_i32m1_b32(rem, 0, vl);
                        m_div = __riscv_vmand_mm_b32(m_div, m_need, vl);
                        m_prime =
                            __riscv_vmand_mm_b32(m_prime, __riscv_vmnot_m_b32(m_div, vl), vl);
                    }
                }

                for (int d = 3;; d += 2) {
                    long long dd_ll = (long long)d * (long long)d;
                    if (dd_ll > 2147483647LL) {
                        break;
                    }
                    int dd = (int)dd_ll;

                    vbool32_t m_need =
                        __riscv_vmand_mm_b32(m_prime, __riscv_vmsge_vx_i32m1_b32(vmid, dd, vl), vl);
                    if (__riscv_vcpop_m_b32(m_need, vl) == 0) {
                        break;
                    }

                    vint32m1_t rem = __riscv_vrem_vx_i32m1_m(m_need, vmid, d, vl);
                    vbool32_t m_div = __riscv_vmseq_vx_i32m1_b32(rem, 0, vl);
                    m_div = __riscv_vmand_mm_b32(m_div, m_need, vl);
                    m_prime = __riscv_vmand_mm_b32(m_prime, __riscv_vmnot_m_b32(m_div, vl), vl);
                }

                vacc = __riscv_vadd_vx_i32m1_m(m_prime, vacc, 1, vl);
            }

            c += (int)vl;
        }
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl_step);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vl_step);
    return __riscv_vmv_x_s_i32m1_i32(vred);
}
