/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4095
 * Dataset record id: teacher::codenet_9d5a7ec019e76c55_variant_b::grounded_direct_v1
 * sample_id: codenet_9d5a7ec019e76c55_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_fp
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
int classify_scanline_blocks(const double *grid, int rows, int cols, int stride, double level, unsigned char *mask) {
    if (grid == 0 || mask == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    int total = rows * cols;
    for (int i = 0; i < total; ++i) {
        mask[i] = 0u;
    }
    if (rows < 3 || cols < 3) {
        return 0;
    }

    int selected = 0;
    for (int r = 1; r < rows - 1; ++r) {
        int crossings = 0;
        for (int c = 1; c < cols; ++c) {
            double a = grid[r * stride + (c - 1)];
            double b = grid[r * stride + c];
            if ((a <= level && b > level) || (a > level && b <= level)) {
                crossings++;
            }

            if (c < cols - 1) {
                int inside = crossings & 1;
                double block_sum = 0.0;
                for (int dr = -1; dr <= 1; ++dr) {
                    const double *row_ptr = grid + (r + dr) * stride + (c - 1);
                    for (int dc = 0; dc < 3; ++dc) {
                        block_sum += row_ptr[dc];
                    }
                }

                if (inside && block_sum > level * 9.0) {
                    mask[r * cols + c] = 1u;
                    selected++;
                }
            }
        }
    }

    return selected;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int classify_scanline_blocks(const double *grid, int rows, int cols, int stride, double level, unsigned char *mask)
{
    if (grid == 0 || mask == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return 0;
    }

    int total = rows * cols;
    for (int i = 0; i < total; ) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(total - i));
        vuint8m1_t z = __riscv_vmv_v_x_u8m1(0, vl);
        __riscv_vse8_v_u8m1((uint8_t *)(mask + i), z, vl);
        i += (int)vl;
    }
    if (rows < 3 || cols < 3) {
        return 0;
    }

    double level9 = level * 9.0;

    size_t vlmax = __riscv_vsetvlmax_e64m1();
    vint64m1_t vsel_acc = __riscv_vmv_v_x_i64m1(0, vlmax);

    uint8_t inside_arr[cols];

    for (int r = 1; r < rows - 1; ++r) {
        int crossings = 0;
        inside_arr[0] = 0u;
        for (int c = 1; c < cols; ++c) {
            double a = grid[r * stride + (c - 1)];
            double b = grid[r * stride + c];
            if ((a <= level && b > level) || (a > level && b <= level)) {
                crossings++;
            }
            if (c < cols - 1) {
                inside_arr[c] = (uint8_t)(crossings & 1);
            }
        }

        const double *g_m1 = grid + (r - 1) * stride;
        const double *g_0 = grid + r * stride;
        const double *g_p1 = grid + (r + 1) * stride;
        int row_off = r * cols;

        int n = cols - 2;
        for (int j = 0; j < n; ) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)(n - j));

            vfloat64m1_t bs = __riscv_vfmv_v_f_f64m1(0.0, vl);
            bs = __riscv_vfadd_vv_f64m1(bs, __riscv_vle64_v_f64m1(g_m1 + j, vl), vl);
            bs = __riscv_vfadd_vv_f64m1(bs, __riscv_vle64_v_f64m1(g_m1 + j + 1, vl), vl);
            bs = __riscv_vfadd_vv_f64m1(bs, __riscv_vle64_v_f64m1(g_m1 + j + 2, vl), vl);
            bs = __riscv_vfadd_vv_f64m1(bs, __riscv_vle64_v_f64m1(g_0 + j, vl), vl);
            bs = __riscv_vfadd_vv_f64m1(bs, __riscv_vle64_v_f64m1(g_0 + j + 1, vl), vl);
            bs = __riscv_vfadd_vv_f64m1(bs, __riscv_vle64_v_f64m1(g_0 + j + 2, vl), vl);
            bs = __riscv_vfadd_vv_f64m1(bs, __riscv_vle64_v_f64m1(g_p1 + j, vl), vl);
            bs = __riscv_vfadd_vv_f64m1(bs, __riscv_vle64_v_f64m1(g_p1 + j + 1, vl), vl);
            bs = __riscv_vfadd_vv_f64m1(bs, __riscv_vle64_v_f64m1(g_p1 + j + 2, vl), vl);

            vbool64_t mask_sum = __riscv_vmfgt_vf_f64m1_b64(bs, level9, vl);

            size_t vli = __riscv_vsetvl_e8mf8(vl);
            vuint8mf8_t vinside = __riscv_vle8_v_u8mf8(inside_arr + (j + 1), vli);
            vbool64_t mask_inside =
                __riscv_vmnot_m_b64(__riscv_vmseq_vx_u8mf8_b64(vinside, 0u, vli), vli);

            vbool64_t mask_sel = __riscv_vmand_mm_b64(mask_sum, mask_inside, vl);

            vuint8mf8_t vzero_u = __riscv_vmv_v_x_u8mf8(0u, vli);
            vuint8mf8_t vone_u = __riscv_vmv_v_x_u8mf8(1u, vli);
            vuint8mf8_t vout = __riscv_vmerge_vvm_u8mf8(vzero_u, vone_u, mask_sel, vli);
            __riscv_vse8_v_u8mf8((uint8_t *)(mask + row_off + (j + 1)), vout, vli);

            vint64m1_t vzero_i = __riscv_vmv_v_x_i64m1(0, vl);
            vint64m1_t vone_i = __riscv_vmv_v_x_i64m1(1, vl);
            vint64m1_t vcnt = __riscv_vmerge_vvm_i64m1(vzero_i, vone_i, mask_sel, vl);
            vsel_acc = __riscv_vadd_vv_i64m1(vsel_acc, vcnt, vl);

            j += (int)vl;
        }
    }

    vlmax = __riscv_vsetvlmax_e64m1();
    vint64m1_t vzero_i = __riscv_vmv_v_x_i64m1(0, vlmax);
    vint64m1_t vred = __riscv_vredsum_vs_i64m1_i64m1(vsel_acc, vzero_i, vlmax);
    int64_t selected;
    __riscv_vse64_v_i64m1(&selected, vred, 1);
    return (int)selected;
}
