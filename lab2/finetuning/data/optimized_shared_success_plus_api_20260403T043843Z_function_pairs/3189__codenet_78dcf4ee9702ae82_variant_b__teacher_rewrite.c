/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3189
 * Dataset record id: teacher::codenet_78dcf4ee9702ae82_variant_b::grounded_direct_v1
 * sample_id: codenet_78dcf4ee9702ae82_variant_b
 * split: train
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
void summarize_block_neighbors(const int *grid, int rows, int cols, int block_rows, int block_cols, int *output, int *returnSize)
{
    int r, c, i, j;
    int count = 0;
    int out_idx = 0;

    if (returnSize == 0) {
        return;
    }
    if (grid == 0 || output == 0 || rows <= 0 || cols <= 0 || block_rows <= 0 || block_cols <= 0) {
        *returnSize = 0;
        return;
    }

    for (r = 0; r + block_rows <= rows; r += block_rows) {
        for (c = 0; c + block_cols <= cols; c += block_cols) {
            count++;
        }
    }
    *returnSize = count;

    for (r = 0; r + block_rows <= rows; r += block_rows) {
        for (c = 0; c + block_cols <= cols; c += block_cols) {
            int score = 0;
            for (i = r; i < r + block_rows; ++i) {
                for (j = c; j < c + block_cols; ++j) {
                    int center = grid[i * cols + j];
                    if (i + 1 < r + block_rows) {
                        int d = center - grid[(i + 1) * cols + j];
                        score += (d >= 0) ? d : -d;
                    }
                    if (j + 1 < c + block_cols) {
                        int d = center - grid[i * cols + (j + 1)];
                        score += (d >= 0) ? d : -d;
                    }
                }
            }
            output[out_idx++] = score;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void summarize_block_neighbors(const int *grid, int rows, int cols, int block_rows, int block_cols, int *output, int *returnSize)
{
    if (returnSize == 0) {
        return;
    }
    if (grid == 0 || output == 0 || rows <= 0 || cols <= 0 || block_rows <= 0 || block_cols <= 0) {
        *returnSize = 0;
        return;
    }

    int r_blocks = rows / block_rows;
    int c_blocks = cols / block_cols;
    int count = r_blocks * c_blocks;
    *returnSize = count;

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vlmax);

    int out_idx = 0;
    for (int rb = 0, r = 0; rb < r_blocks; ++rb, r += block_rows) {
        for (int cb = 0, c = 0; cb < c_blocks; ++cb, c += block_cols) {
            vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

            for (int bi = 0; bi < block_rows; ++bi) {
                const int32_t *row_ptr = (const int32_t *)(grid + (r + bi) * cols + c);

                if (bi + 1 < block_rows) {
                    const int32_t *down_ptr = (const int32_t *)(grid + (r + bi + 1) * cols + c);
                    for (size_t off = 0; off < (size_t)block_cols; off += vlmax) {
                        size_t remaining = (size_t)block_cols - off;
                        size_t chunk = remaining < vlmax ? remaining : vlmax;
                        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)chunk, vlmax);

                        vint32m1_t vc = __riscv_vle32_v_i32m1_m(m, row_ptr + off, vlmax);
                        vint32m1_t vd = __riscv_vle32_v_i32m1_m(m, down_ptr + off, vlmax);
                        vc = __riscv_vmerge_vvm_i32m1(vzero32, vc, m, vlmax);
                        vd = __riscv_vmerge_vvm_i32m1(vzero32, vd, m, vlmax);

                        vint32m1_t diff = __riscv_vsub_vv_i32m1(vc, vd, vlmax);
                        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(diff, 0, vlmax);
                        vint32m1_t neg = __riscv_vneg_v_i32m1(diff, vlmax);
                        vint32m1_t absd = __riscv_vmerge_vvm_i32m1(diff, neg, mneg, vlmax);

                        vint64m2_t abs64 = __riscv_vwadd_vx_i64m2(absd, 0, vlmax);
                        vacc = __riscv_vadd_vv_i64m2(vacc, abs64, vlmax);
                    }
                }

                if (block_cols > 1) {
                    size_t total = (size_t)block_cols - 1;
                    for (size_t off = 0; off < total; off += vlmax) {
                        size_t remaining = total - off;
                        size_t chunk = remaining < vlmax ? remaining : vlmax;
                        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)chunk, vlmax);

                        vint32m1_t vl = __riscv_vle32_v_i32m1_m(m, row_ptr + off, vlmax);
                        vint32m1_t vr = __riscv_vle32_v_i32m1_m(m, row_ptr + off + 1, vlmax);
                        vl = __riscv_vmerge_vvm_i32m1(vzero32, vl, m, vlmax);
                        vr = __riscv_vmerge_vvm_i32m1(vzero32, vr, m, vlmax);

                        vint32m1_t diff = __riscv_vsub_vv_i32m1(vl, vr, vlmax);
                        vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(diff, 0, vlmax);
                        vint32m1_t neg = __riscv_vneg_v_i32m1(diff, vlmax);
                        vint32m1_t absd = __riscv_vmerge_vvm_i32m1(diff, neg, mneg, vlmax);

                        vint64m2_t abs64 = __riscv_vwadd_vx_i64m2(absd, 0, vlmax);
                        vacc = __riscv_vadd_vv_i64m2(vacc, abs64, vlmax);
                    }
                }
            }

            vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
            vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vlmax);
            int64_t score64 = 0;
            __riscv_vse64_v_i64m1(&score64, red, 1);
            output[out_idx++] = (int)score64;
        }
    }
}
