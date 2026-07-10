/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6717
 * Dataset record id: teacher::codenet_330591e007962fde_variant_b::grounded_direct_v1
 * sample_id: codenet_330591e007962fde_variant_b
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
int compute_block_mismatch_map(const int *expected, const int *actual, int *mismatch, int rows, int cols, int stride)
{
    if (expected == 0 || actual == 0 || mismatch == 0) return -1;
    if (rows < 3 || cols < 3 || stride < cols) return -1;

    for (int r = 0; r < rows; ++r) {
        int row_off = r * stride;
        mismatch[row_off] = 0;
        mismatch[row_off + cols - 1] = 0;
    }
    for (int c = 0; c < cols; ++c) {
        mismatch[c] = 0;
        mismatch[(rows - 1) * stride + c] = 0;
    }

    int nonzero_cells = 0;
    for (int br = 1; br < rows - 1; br += 2) {
        int r_end = br + 2;
        if (r_end > rows - 1) r_end = rows - 1;

        for (int bc = 1; bc < cols - 1; bc += 4) {
            int c_end = bc + 4;
            if (c_end > cols - 1) c_end = cols - 1;

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    int center = r * stride + c;
                    int sum = 0;

                    for (int dr = -1; dr <= 1; ++dr) {
                        int base = (r + dr) * stride + (c - 1);
                        for (int dc = 0; dc < 3; ++dc) {
                            int idx = base + dc;
                            int diff = expected[idx] - actual[idx];
                            if (diff < 0) diff = -diff;
                            if (dr == 0 && dc == 1) diff += diff;
                            sum += diff;
                        }
                    }

                    mismatch[center] = sum;
                    if (sum != 0) ++nonzero_cells;
                }
            }
        }
    }

    return nonzero_cells;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_block_mismatch_map(const int *expected, const int *actual, int *mismatch, int rows, int cols, int stride)
{
    if (expected == 0 || actual == 0 || mismatch == 0) return -1;
    if (rows < 3 || cols < 3 || stride < cols) return -1;

    for (int r = 0; r < rows; ++r) {
        int row_off = r * stride;
        mismatch[row_off] = 0;
        mismatch[row_off + cols - 1] = 0;
    }
    for (int c = 0; c < cols; ++c) {
        mismatch[c] = 0;
        mismatch[(rows - 1) * stride + c] = 0;
    }

    const int32_t *expected32 = (const int32_t *)expected;
    const int32_t *actual32 = (const int32_t *)actual;
    int32_t *mismatch32 = (int32_t *)mismatch;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vcnt = __riscv_vmv_v_x_u32m1(0, vlmax);

    for (int r = 1; r < rows - 1; ++r) {
        int row_base = r * stride;
        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

            for (int dr = -1; dr <= 1; ++dr) {
                int base = (r + dr) * stride + (c - 1);

                vint32m1_t ve0 = __riscv_vle32_v_i32m1(expected32 + base, vl);
                vint32m1_t va0 = __riscv_vle32_v_i32m1(actual32 + base, vl);
                vint32m1_t vd0 = __riscv_vsub_vv_i32m1(ve0, va0, vl);
                vint32m1_t vab0 = __riscv_vmax_vv_i32m1(vd0, __riscv_vsub_vv_i32m1(vzero, vd0, vl), vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vab0, vl);

                vint32m1_t ve1 = __riscv_vle32_v_i32m1(expected32 + base + 1, vl);
                vint32m1_t va1 = __riscv_vle32_v_i32m1(actual32 + base + 1, vl);
                vint32m1_t vd1 = __riscv_vsub_vv_i32m1(ve1, va1, vl);
                vint32m1_t vab1 = __riscv_vmax_vv_i32m1(vd1, __riscv_vsub_vv_i32m1(vzero, vd1, vl), vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vab1, vl);
                if (dr == 0) {
                    vacc = __riscv_vadd_vv_i32m1(vacc, vab1, vl);
                }

                vint32m1_t ve2 = __riscv_vle32_v_i32m1(expected32 + base + 2, vl);
                vint32m1_t va2 = __riscv_vle32_v_i32m1(actual32 + base + 2, vl);
                vint32m1_t vd2 = __riscv_vsub_vv_i32m1(ve2, va2, vl);
                vint32m1_t vab2 = __riscv_vmax_vv_i32m1(vd2, __riscv_vsub_vv_i32m1(vzero, vd2, vl), vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vab2, vl);
            }

            __riscv_vse32_v_i32m1(mismatch32 + row_base + c, vacc, vl);
            vbool32_t nz = __riscv_vmsne_vx_i32m1_b32(vacc, 0, vl);
            vuint32m1_t inc = __riscv_vmerge_vxm_u32m1(__riscv_vmv_v_x_u32m1(0, vl), 1, nz, vl);
            vcnt = __riscv_vadd_vv_u32m1(vcnt, inc, vl);

            c += (int)vl;
        }
    }

    vuint32m1_t vsum = __riscv_vredsum_vs_u32m1_u32m1(vcnt, __riscv_vmv_v_x_u32m1(0, vlmax), vlmax);
    int nonzero_cells = (int)__riscv_vmv_x_s_u32m1_u32(vsum);
    return nonzero_cells;
}
