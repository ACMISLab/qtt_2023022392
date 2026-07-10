/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3426
 * Dataset record id: teacher::codenet_82085518259c055b_variant_b::grounded_direct_v1
 * sample_id: codenet_82085518259c055b_variant_b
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
int tiled_neighborhood_consistency(const int *src, const int *ref, int rows, int cols, int tolerance) {
    if (rows < 3 || cols < 3) {
        return 0;
    }

    int hits = 0;
    for (int br = 1; br < rows - 1; br += 2) {
        int r_end = br + 2;
        if (r_end > rows - 1) {
            r_end = rows - 1;
        }

        for (int bc = 1; bc < cols - 1; bc += 2) {
            int c_end = bc + 2;
            if (c_end > cols - 1) {
                c_end = cols - 1;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int sum = 0;
                    for (int dr = -1; dr <= 1; ++dr) {
                        int base = (r + dr) * cols + (c - 1);
                        sum += ref[base] + ref[base + 1] + ref[base + 2];
                    }

                    int avg = sum / 9;
                    int diff = src[r * cols + c] - avg;
                    if (diff < 0) {
                        diff = -diff;
                    }
                    if (diff <= tolerance) {
                        hits++;
                    }
                }
            }
        }
    }

    return hits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int tiled_neighborhood_consistency(const int *src, const int *ref, int rows, int cols, int tolerance)
{
    if (rows < 3 || cols < 3) {
        return 0;
    }

    int interior_cols = cols - 2;
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    size_t full = (size_t)interior_cols / vlmax;
    size_t rem = (size_t)interior_cols - full * vlmax;
    vbool32_t mrem = __riscv_vmsltu_vx_u32m1_b32(vid, rem, vlmax);

    vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vlmax);
    vint32m1_t vhit = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int r = 1; r < rows - 1; ++r) {
        const int *refm1 = ref + (r - 1) * cols;
        const int *ref0 = ref + r * cols;
        const int *refp1 = ref + (r + 1) * cols;
        const int *src0 = src + r * cols;

        size_t c = 1;
        for (size_t chunk = 0; chunk < full; ++chunk) {
            const int *p0 = refm1 + (ptrdiff_t)c - 1;
            const int *p1 = ref0 + (ptrdiff_t)c - 1;
            const int *p2 = refp1 + (ptrdiff_t)c - 1;

            vint32m1_t a0 = __riscv_vle32_v_i32m1((const int32_t *)p0, vlmax);
            vint32m1_t a1 = __riscv_vle32_v_i32m1((const int32_t *)(p0 + 1), vlmax);
            vint32m1_t a2 = __riscv_vle32_v_i32m1((const int32_t *)(p0 + 2), vlmax);
            vint32m1_t sum = __riscv_vadd_vv_i32m1(a0, a1, vlmax);
            sum = __riscv_vadd_vv_i32m1(sum, a2, vlmax);

            a0 = __riscv_vle32_v_i32m1((const int32_t *)p1, vlmax);
            a1 = __riscv_vle32_v_i32m1((const int32_t *)(p1 + 1), vlmax);
            a2 = __riscv_vle32_v_i32m1((const int32_t *)(p1 + 2), vlmax);
            vint32m1_t rowsum = __riscv_vadd_vv_i32m1(a0, a1, vlmax);
            rowsum = __riscv_vadd_vv_i32m1(rowsum, a2, vlmax);
            sum = __riscv_vadd_vv_i32m1(sum, rowsum, vlmax);

            a0 = __riscv_vle32_v_i32m1((const int32_t *)p2, vlmax);
            a1 = __riscv_vle32_v_i32m1((const int32_t *)(p2 + 1), vlmax);
            a2 = __riscv_vle32_v_i32m1((const int32_t *)(p2 + 2), vlmax);
            rowsum = __riscv_vadd_vv_i32m1(a0, a1, vlmax);
            rowsum = __riscv_vadd_vv_i32m1(rowsum, a2, vlmax);
            sum = __riscv_vadd_vv_i32m1(sum, rowsum, vlmax);

            vint32m1_t avg = __riscv_vdiv_vx_i32m1(sum, 9, vlmax);
            vint32m1_t srcv = __riscv_vle32_v_i32m1((const int32_t *)(src0 + (ptrdiff_t)c), vlmax);
            vint32m1_t diff = __riscv_vsub_vv_i32m1(srcv, avg, vlmax);
            vint32m1_t neg = __riscv_vrsub_vx_i32m1(diff, 0, vlmax);
            vint32m1_t absdiff = __riscv_vmax_vv_i32m1(diff, neg, vlmax);
            vbool32_t m = __riscv_vmsle_vx_i32m1_b32(absdiff, tolerance, vlmax);
            vhit = __riscv_vadd_vv_i32m1_m(m, vhit, vone, vlmax);

            c += vlmax;
        }

        if (rem) {
            const int *p0 = refm1 + (ptrdiff_t)c - 1;
            const int *p1 = ref0 + (ptrdiff_t)c - 1;
            const int *p2 = refp1 + (ptrdiff_t)c - 1;

            vint32m1_t a0 = __riscv_vle32_v_i32m1_m(mrem, (const int32_t *)p0, vlmax);
            vint32m1_t a1 = __riscv_vle32_v_i32m1_m(mrem, (const int32_t *)(p0 + 1), vlmax);
            vint32m1_t a2 = __riscv_vle32_v_i32m1_m(mrem, (const int32_t *)(p0 + 2), vlmax);
            vint32m1_t sum = __riscv_vadd_vv_i32m1(a0, a1, vlmax);
            sum = __riscv_vadd_vv_i32m1(sum, a2, vlmax);

            a0 = __riscv_vle32_v_i32m1_m(mrem, (const int32_t *)p1, vlmax);
            a1 = __riscv_vle32_v_i32m1_m(mrem, (const int32_t *)(p1 + 1), vlmax);
            a2 = __riscv_vle32_v_i32m1_m(mrem, (const int32_t *)(p1 + 2), vlmax);
            vint32m1_t rowsum = __riscv_vadd_vv_i32m1(a0, a1, vlmax);
            rowsum = __riscv_vadd_vv_i32m1(rowsum, a2, vlmax);
            sum = __riscv_vadd_vv_i32m1(sum, rowsum, vlmax);

            a0 = __riscv_vle32_v_i32m1_m(mrem, (const int32_t *)p2, vlmax);
            a1 = __riscv_vle32_v_i32m1_m(mrem, (const int32_t *)(p2 + 1), vlmax);
            a2 = __riscv_vle32_v_i32m1_m(mrem, (const int32_t *)(p2 + 2), vlmax);
            rowsum = __riscv_vadd_vv_i32m1(a0, a1, vlmax);
            rowsum = __riscv_vadd_vv_i32m1(rowsum, a2, vlmax);
            sum = __riscv_vadd_vv_i32m1(sum, rowsum, vlmax);

            vint32m1_t avg = __riscv_vdiv_vx_i32m1(sum, 9, vlmax);
            vint32m1_t srcv = __riscv_vle32_v_i32m1_m(mrem, (const int32_t *)(src0 + (ptrdiff_t)c), vlmax);
            vint32m1_t diff = __riscv_vsub_vv_i32m1(srcv, avg, vlmax);
            vint32m1_t neg = __riscv_vrsub_vx_i32m1(diff, 0, vlmax);
            vint32m1_t absdiff = __riscv_vmax_vv_i32m1(diff, neg, vlmax);
            vbool32_t mtol = __riscv_vmsle_vx_i32m1_b32(absdiff, tolerance, vlmax);
            vbool32_t m = __riscv_vmand_mm_b32(mrem, mtol, vlmax);
            vhit = __riscv_vadd_vv_i32m1_m(m, vhit, vone, vlmax);
        }
    }

    vint32m1_t vtotal = __riscv_vredsum_vs_i32m1_i32m1(vhit, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
    return __riscv_vmv_x_s_i32m1_i32(vtotal);
}
