/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6824
 * Dataset record id: teacher::codenet_5e10f21e3ba5abfa_variant_b::grounded_direct_v1
 * sample_id: codenet_5e10f21e3ba5abfa_variant_b
 * split: val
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
int find_consensus_station(const int *traffic, int n)
{
    if (n <= 0 || traffic == 0) {
        return -1;
    }

    int candidate = -1;

    for (int i = 0; i < n; ++i) {
        int inbound = 0;
        int outbound = 0;
        const int *row = traffic + i * n;

        for (int j = 0; j < n; ++j) {
            if (i == j) {
                continue;
            }

            if (row[j] != 0) {
                ++outbound;
            }

            if (traffic[j * n + i] != 0) {
                ++inbound;
            }
        }

        if (inbound == n - 1 && outbound == 0) {
            if (candidate != -1) {
                return -1;
            }
            candidate = i;
        }
    }

    return candidate;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_consensus_station(const int *traffic, int n)
{
    if (n <= 0 || traffic == 0) {
        return -1;
    }

    int candidate = -1;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    int vstep = (int)vlmax;
    ptrdiff_t col_stride = (ptrdiff_t)n * (ptrdiff_t)sizeof(int);
    vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < n; ++i) {
        const int *row = traffic + (ptrdiff_t)i * (ptrdiff_t)n;
        vint32m1_t vcnt_out = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vcnt_in = __riscv_vmv_v_x_i32m1(0, vlmax);
        int tail_out = 0;
        int tail_in = 0;

        int j = 0;
        for (; j + vstep <= n; j += vstep) {
            vint32m1_t vrow = __riscv_vle32_v_i32m1(row + j, vlmax);
            vbool32_t mz_row = __riscv_vmsne_vx_i32m1_b32(vrow, 0, vlmax);
            vint32m1_t inc_out = __riscv_vmerge_vxm_i32m1(vone, 0, mz_row, vlmax);
            vcnt_out = __riscv_vadd_vv_i32m1(vcnt_out, inc_out, vlmax);

            const int *colp = traffic + (ptrdiff_t)j * (ptrdiff_t)n + i;
            vint32m1_t vcol = __riscv_vlse32_v_i32m1(colp, col_stride, vlmax);
            vbool32_t mz_col = __riscv_vmsne_vx_i32m1_b32(vcol, 0, vlmax);
            vint32m1_t inc_in = __riscv_vmerge_vxm_i32m1(vone, 0, mz_col, vlmax);
            vcnt_in = __riscv_vadd_vv_i32m1(vcnt_in, inc_in, vlmax);
        }

        for (; j < n; ++j) {
            if (row[j] != 0) {
                ++tail_out;
            }
            if (traffic[(ptrdiff_t)j * (ptrdiff_t)n + i] != 0) {
                ++tail_in;
            }
        }

        vint32m1_t vrs_out = __riscv_vredsum_vs_i32m1_i32m1(vcnt_out, vzero, vlmax);
        int outbound = __riscv_vmv_x_s_i32m1_i32(vrs_out) + tail_out;
        vint32m1_t vrs_in = __riscv_vredsum_vs_i32m1_i32m1(vcnt_in, vzero, vlmax);
        int inbound = __riscv_vmv_x_s_i32m1_i32(vrs_in) + tail_in;

        int diag = traffic[(ptrdiff_t)i * (ptrdiff_t)n + i];
        if (diag != 0) {
            --outbound;
            --inbound;
        }

        if (inbound == n - 1 && outbound == 0) {
            if (candidate != -1) {
                return -1;
            }
            candidate = i;
        }
    }

    return candidate;
}
