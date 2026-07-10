/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1656
 * Dataset record id: teacher::codenet_3afc484537de0d93_variant_a::grounded_direct_v1
 * sample_id: codenet_3afc484537de0d93_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: vec1d_int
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
int closure_accumulate_stride(const unsigned char *graph,
                              unsigned char *reach,
                              int n,
                              int stride,
                              int *row_sums)
{
    int row, col, pivot;
    int total = 0;

    for (row = 0; row < n; ++row) {
        int row_base = row * stride;
        int sum = 0;
        for (col = 0; col < n; ++col) {
            unsigned char v = graph[row_base + col] ? 1u : 0u;
            reach[row_base + col] = v;
            sum += (int)v;
        }
        row_sums[row] = sum;
    }

    for (pivot = 0; pivot < n; ++pivot) {
        int pivot_base = pivot * stride;
        for (row = 0; row < n; ++row) {
            int row_base = row * stride;
            if (reach[row_base + pivot] == 0u) {
                continue;
            }
            for (col = 0; col < n; ++col) {
                int idx = row_base + col;
                if (reach[idx] == 0u && reach[pivot_base + col] != 0u) {
                    reach[idx] = 1u;
                    row_sums[row] += 1;
                }
            }
        }
    }

    for (row = 0; row < n; ++row) {
        total += row_sums[row];
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int closure_accumulate_stride(const unsigned char *graph,
                              unsigned char *reach,
                              int n,
                              int stride,
                              int *row_sums)
{
    if (n <= 0) {
        return 0;
    }

    __SIZE_TYPE__ n_sz = (__SIZE_TYPE__)n;
    __SIZE_TYPE__ vl = (__SIZE_TYPE__)__riscv_vsetvl_e8m2(n_sz);

    vuint8m2_t vzero8 = __riscv_vmv_v_x_u8m2(0, (__SIZE_TYPE__)vl);
    vuint16m4_t vzero16 = __riscv_vmv_v_x_u16m4(0, (__SIZE_TYPE__)vl);
    vuint16m1_t vred0 = __riscv_vmv_v_x_u16m1(0, 1);

    __SIZE_TYPE__ vec_end = (n_sz / vl) * vl;

    for (int row = 0; row < n; ++row) {
        const unsigned char *g = graph + (__PTRDIFF_TYPE__)row * (__PTRDIFF_TYPE__)stride;
        unsigned char *r = reach + (__PTRDIFF_TYPE__)row * (__PTRDIFF_TYPE__)stride;

        vuint16m4_t vsum = vzero16;
        int tail_sum = 0;

        for (__SIZE_TYPE__ col = 0; col < vec_end; col += vl) {
            vuint8m2_t vg = __riscv_vle8_v_u8m2(g + col, (__SIZE_TYPE__)vl);
            vbool4_t m = __riscv_vmsne_vx_u8m2_b4(vg, 0, (__SIZE_TYPE__)vl);
            vuint8m2_t vr = __riscv_vmerge_vxm_u8m2(vzero8, 1, m, (__SIZE_TYPE__)vl);
            __riscv_vse8_v_u8m2(r + col, vr, (__SIZE_TYPE__)vl);
            vuint16m4_t w = __riscv_vwaddu_vx_u16m4(vr, 0, (__SIZE_TYPE__)vl);
            vsum = __riscv_vadd_vv_u16m4(vsum, w, (__SIZE_TYPE__)vl);
        }

        for (__SIZE_TYPE__ col = vec_end; col < n_sz; ++col) {
            unsigned char v = g[col] ? 1u : 0u;
            r[col] = v;
            tail_sum += (int)v;
        }

        vuint16m1_t red = __riscv_vredsum_vs_u16m4_u16m1(vsum, vred0, (__SIZE_TYPE__)vl);
        unsigned short sum = (unsigned short)__riscv_vmv_x_s_u16m1_u16(red);
        row_sums[row] = (int)sum + tail_sum;
    }

    for (int pivot = 0; pivot < n; ++pivot) {
        const unsigned char *piv = reach + (__PTRDIFF_TYPE__)pivot * (__PTRDIFF_TYPE__)stride;

        for (int row = 0; row < n; ++row) {
            unsigned char *r = reach + (__PTRDIFF_TYPE__)row * (__PTRDIFF_TYPE__)stride;
            if (r[pivot] == 0u) {
                continue;
            }

            vuint16m4_t vadd = vzero16;
            int tail_add = 0;

            for (__SIZE_TYPE__ col = 0; col < vec_end; col += vl) {
                vuint8m2_t vrow = __riscv_vle8_v_u8m2(r + col, (__SIZE_TYPE__)vl);
                vuint8m2_t vpiv = __riscv_vle8_v_u8m2(piv + col, (__SIZE_TYPE__)vl);
                vuint8m2_t vnew = __riscv_vand_vv_u8m2(vpiv, __riscv_vnot_v_u8m2(vrow, (__SIZE_TYPE__)vl), (__SIZE_TYPE__)vl);
                vuint8m2_t vupd = __riscv_vor_vv_u8m2(vrow, vpiv, (__SIZE_TYPE__)vl);
                __riscv_vse8_v_u8m2(r + col, vupd, (__SIZE_TYPE__)vl);
                vuint16m4_t w = __riscv_vwaddu_vx_u16m4(vnew, 0, (__SIZE_TYPE__)vl);
                vadd = __riscv_vadd_vv_u16m4(vadd, w, (__SIZE_TYPE__)vl);
            }

            for (__SIZE_TYPE__ col = vec_end; col < n_sz; ++col) {
                if (r[col] == 0u && piv[col] != 0u) {
                    r[col] = 1u;
                    tail_add += 1;
                }
            }

            vuint16m1_t red = __riscv_vredsum_vs_u16m4_u16m1(vadd, vred0, (__SIZE_TYPE__)vl);
            unsigned short inc = (unsigned short)__riscv_vmv_x_s_u16m1_u16(red);
            row_sums[row] += (int)inc + tail_add;
        }
    }

    int total = 0;
    for (int row = 0; row < n; ++row) {
        total += row_sums[row];
    }
    return total;
}
