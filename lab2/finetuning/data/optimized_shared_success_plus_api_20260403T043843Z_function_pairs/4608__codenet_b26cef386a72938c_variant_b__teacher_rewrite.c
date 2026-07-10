/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4608
 * Dataset record id: teacher::codenet_b26cef386a72938c_variant_b::grounded_direct_v1
 * sample_id: codenet_b26cef386a72938c_variant_b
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
int neighborhood_match_delta(const int *a, const int *b, int rows, int cols, int stride) {
    if (!a || !b || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    int neighborhood_hits = 0;
    int direct_misses = 0;

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            int v = a[i * stride + j];
            int found = 0;

            int r0 = (i > 0) ? (i - 1) : i;
            int r1 = (i + 1 < rows) ? (i + 1) : i;
            int c0 = (j > 0) ? (j - 1) : j;
            int c1 = (j + 1 < cols) ? (j + 1) : j;

            for (int r = r0; r <= r1 && !found; ++r) {
                for (int c = c0; c <= c1; ++c) {
                    if (b[r * stride + c] == v) {
                        found = 1;
                        break;
                    }
                }
            }

            neighborhood_hits += found;
            if (v != b[i * stride + j]) {
                direct_misses++;
            }
        }
    }

    return neighborhood_hits - direct_misses;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_match_delta(const int *a, const int *b, int rows, int cols, int stride)
{
    if (!a || !b || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    int delta_sum = 0;

    if (cols <= 2) {
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) {
                int v = a[i * stride + j];
                int found = 0;

                int r0 = (i > 0) ? (i - 1) : i;
                int r1 = (i + 1 < rows) ? (i + 1) : i;
                int c0 = (j > 0) ? (j - 1) : j;
                int c1 = (j + 1 < cols) ? (j + 1) : j;

                for (int r = r0; r <= r1 && !found; ++r) {
                    const int *row_b = b + r * stride;
                    for (int c = c0; c <= c1; ++c) {
                        if (row_b[c] == v) {
                            found = 1;
                            break;
                        }
                    }
                }

                delta_sum += found;
                if (v != b[i * stride + j]) {
                    delta_sum -= 1;
                }
            }
        }
        return delta_sum;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)(cols - 2));
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < rows; ++i) {
        const int *row_a = a + i * stride;
        const int *row_b = b + i * stride;

        {
            int v = row_a[0];
            int found = 0;
            int r0 = (i > 0) ? (i - 1) : i;
            int r1 = (i + 1 < rows) ? (i + 1) : i;
            for (int r = r0; r <= r1 && !found; ++r) {
                const int *rb = b + r * stride;
                if (rb[0] == v || rb[1] == v) {
                    found = 1;
                }
            }
            delta_sum += found;
            if (v != row_b[0]) {
                delta_sum -= 1;
            }
        }

        {
            int j = cols - 1;
            int v = row_a[j];
            int found = 0;
            int r0 = (i > 0) ? (i - 1) : i;
            int r1 = (i + 1 < rows) ? (i + 1) : i;
            for (int r = r0; r <= r1 && !found; ++r) {
                const int *rb = b + r * stride;
                if (rb[j - 1] == v || rb[j] == v) {
                    found = 1;
                }
            }
            delta_sum += found;
            if (v != row_b[j]) {
                delta_sum -= 1;
            }
        }

        const int *row_b_prev = (i > 0) ? (row_b - stride) : row_b;
        const int *row_b_next = (i + 1 < rows) ? (row_b + stride) : row_b;

        for (int j = 1; j < cols - 1; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - j));
            vint32m1_t va = __riscv_vle32_v_i32m1(row_a + j, vl);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
            vint32m1_t vfound = vzero;

            {
                vint32m1_t vb = __riscv_vle32_v_i32m1(row_b + j - 1, vl);
                vbool32_t meq = __riscv_vmseq_vv_i32m1_b32(va, vb, vl);
                vint32m1_t vhit = __riscv_vmerge_vvm_i32m1(vzero, vone, meq, vl);
                vfound = __riscv_vmax_vv_i32m1(vfound, vhit, vl);
            }
            {
                vint32m1_t vb = __riscv_vle32_v_i32m1(row_b + j, vl);
                vbool32_t meq = __riscv_vmseq_vv_i32m1_b32(va, vb, vl);
                vint32m1_t vhit = __riscv_vmerge_vvm_i32m1(vzero, vone, meq, vl);
                vfound = __riscv_vmax_vv_i32m1(vfound, vhit, vl);
            }
            {
                vint32m1_t vb = __riscv_vle32_v_i32m1(row_b + j + 1, vl);
                vbool32_t meq = __riscv_vmseq_vv_i32m1_b32(va, vb, vl);
                vint32m1_t vhit = __riscv_vmerge_vvm_i32m1(vzero, vone, meq, vl);
                vfound = __riscv_vmax_vv_i32m1(vfound, vhit, vl);
            }

            if (i > 0) {
                {
                    vint32m1_t vb = __riscv_vle32_v_i32m1(row_b_prev + j - 1, vl);
                    vbool32_t meq = __riscv_vmseq_vv_i32m1_b32(va, vb, vl);
                    vint32m1_t vhit = __riscv_vmerge_vvm_i32m1(vzero, vone, meq, vl);
                    vfound = __riscv_vmax_vv_i32m1(vfound, vhit, vl);
                }
                {
                    vint32m1_t vb = __riscv_vle32_v_i32m1(row_b_prev + j, vl);
                    vbool32_t meq = __riscv_vmseq_vv_i32m1_b32(va, vb, vl);
                    vint32m1_t vhit = __riscv_vmerge_vvm_i32m1(vzero, vone, meq, vl);
                    vfound = __riscv_vmax_vv_i32m1(vfound, vhit, vl);
                }
                {
                    vint32m1_t vb = __riscv_vle32_v_i32m1(row_b_prev + j + 1, vl);
                    vbool32_t meq = __riscv_vmseq_vv_i32m1_b32(va, vb, vl);
                    vint32m1_t vhit = __riscv_vmerge_vvm_i32m1(vzero, vone, meq, vl);
                    vfound = __riscv_vmax_vv_i32m1(vfound, vhit, vl);
                }
            }

            if (i + 1 < rows) {
                {
                    vint32m1_t vb = __riscv_vle32_v_i32m1(row_b_next + j - 1, vl);
                    vbool32_t meq = __riscv_vmseq_vv_i32m1_b32(va, vb, vl);
                    vint32m1_t vhit = __riscv_vmerge_vvm_i32m1(vzero, vone, meq, vl);
                    vfound = __riscv_vmax_vv_i32m1(vfound, vhit, vl);
                }
                {
                    vint32m1_t vb = __riscv_vle32_v_i32m1(row_b_next + j, vl);
                    vbool32_t meq = __riscv_vmseq_vv_i32m1_b32(va, vb, vl);
                    vint32m1_t vhit = __riscv_vmerge_vvm_i32m1(vzero, vone, meq, vl);
                    vfound = __riscv_vmax_vv_i32m1(vfound, vhit, vl);
                }
                {
                    vint32m1_t vb = __riscv_vle32_v_i32m1(row_b_next + j + 1, vl);
                    vbool32_t meq = __riscv_vmseq_vv_i32m1_b32(va, vb, vl);
                    vint32m1_t vhit = __riscv_vmerge_vvm_i32m1(vzero, vone, meq, vl);
                    vfound = __riscv_vmax_vv_i32m1(vfound, vhit, vl);
                }
            }

            vint32m1_t vb_center = __riscv_vle32_v_i32m1(row_b + j, vl);
            vbool32_t veq = __riscv_vmseq_vv_i32m1_b32(va, vb_center, vl);
            vint32m1_t veq01 = __riscv_vmerge_vvm_i32m1(vzero, vone, veq, vl);
            vint32m1_t vmiss01 = __riscv_vsub_vv_i32m1(vone, veq01, vl);

            vint32m1_t vdelta = __riscv_vsub_vv_i32m1(vfound, vmiss01, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vdelta, vl);
            j += (int)vl;
        }
    }

    vint32m1_t vinit = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vinit, vlmax);
    delta_sum += (int)__riscv_vmv_x_s_i32m1_i32(vsum);
    return delta_sum;
}
