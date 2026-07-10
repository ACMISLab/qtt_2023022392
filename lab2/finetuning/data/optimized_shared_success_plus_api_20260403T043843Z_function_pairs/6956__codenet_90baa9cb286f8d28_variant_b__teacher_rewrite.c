/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6956
 * Dataset record id: teacher::codenet_90baa9cb286f8d28_variant_b::grounded_direct_v1
 * sample_id: codenet_90baa9cb286f8d28_variant_b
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
long long accumulate_cross_neighbor_links(const int *grid, int rows, int cols) {
    long long prevBand = 0;
    long long total = 0;

    if (grid == 0 || rows < 3 || cols < 3) {
        return 0;
    }

    for (int i = 1; i < rows - 1; ++i) {
        long long bandScore = 0;

        for (int j = 1; j < cols - 1; ++j) {
            int center = grid[i * cols + j];
            if (center == 0) {
                continue;
            }

            int cross = grid[(i - 1) * cols + j]
                      + grid[(i + 1) * cols + j]
                      + grid[i * cols + (j - 1)]
                      + grid[i * cols + (j + 1)];

            if (cross > 0) {
                bandScore += (long long)center * (long long)cross;
            }
        }

        if (bandScore == 0) {
            continue;
        }

        total += bandScore * prevBand;
        prevBand = bandScore;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long accumulate_cross_neighbor_links(const int *grid, int rows, int cols)
{
    long long prevBand = 0;
    long long total = 0;

    if (grid == 0 || rows < 3 || cols < 3) {
        return 0;
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    for (int i = 1; i < rows - 1; ++i) {
        const int *row = grid + (size_t)i * (size_t)cols;
        const int *north = row - cols;
        const int *south = row + cols;

        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

        for (int j = 1; j < cols - 1; j += (int)vlmax) {
            const size_t rem = (size_t)(cols - 1 - j);
            const vbool32_t active = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);

            const vint32m1_t vcenter = __riscv_vle32_v_i32m1_m(active, row + j, vlmax);
            const vint32m1_t vnorth = __riscv_vle32_v_i32m1_m(active, north + j, vlmax);
            const vint32m1_t vsouth = __riscv_vle32_v_i32m1_m(active, south + j, vlmax);
            const vint32m1_t vleft = __riscv_vle32_v_i32m1_m(active, row + j - 1, vlmax);
            const vint32m1_t vright = __riscv_vle32_v_i32m1_m(active, row + j + 1, vlmax);

            vint32m1_t vcross = __riscv_vadd_vv_i32m1(vnorth, vsouth, vlmax);
            vcross = __riscv_vadd_vv_i32m1(vcross, vleft, vlmax);
            vcross = __riscv_vadd_vv_i32m1(vcross, vright, vlmax);

            vbool32_t m = __riscv_vmsne_vx_i32m1_b32(vcenter, 0, vlmax);
            m = __riscv_vmand_mm_b32(m, __riscv_vmsgt_vx_i32m1_b32(vcross, 0, vlmax), vlmax);
            m = __riscv_vmand_mm_b32(m, active, vlmax);

            const vint64m2_t vprod = __riscv_vwmul_vv_i64m2(vcenter, vcross, vlmax);
            vacc = __riscv_vadd_vv_i64m2_m(m, vacc, vprod, vlmax);
        }

        const vint64m1_t vsum =
            __riscv_vredsum_vs_i64m2_i64m1(vacc, __riscv_vmv_v_x_i64m1(0, vlmax), vlmax);
        const long long bandScore = (long long)__riscv_vmv_x_s_i64m1_i64(vsum);

        if (bandScore == 0) {
            continue;
        }

        total += bandScore * prevBand;
        prevBand = bandScore;
    }

    return total;
}
