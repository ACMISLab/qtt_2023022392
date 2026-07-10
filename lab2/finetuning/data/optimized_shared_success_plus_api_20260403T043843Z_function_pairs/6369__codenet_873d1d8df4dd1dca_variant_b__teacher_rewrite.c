/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6369
 * Dataset record id: teacher::codenet_873d1d8df4dd1dca_variant_b::skeleton_first_v1
 * sample_id: codenet_873d1d8df4dd1dca_variant_b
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
int select_next_block_anchor(const int *mdist, const unsigned char *vset, int rows, int cols, int block_h, int block_w)
{
    if (mdist == 0 || vset == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0)
        return -1;

    if (block_h > rows)
        block_h = rows;
    if (block_w > cols)
        block_w = cols;

    int best_anchor = -1;
    long long best_score = 0;
    int found_block = 0;

    for (int r0 = 0; r0 <= rows - block_h; ++r0) {
        for (int c0 = 0; c0 <= cols - block_w; ++c0) {
            long long sum = 0;
            int blocked = 0;

            for (int r = 0; r < block_h && !blocked; ++r) {
                int base = (r0 + r) * cols + c0;
                const int *drow = mdist + base;
                const unsigned char *vrow = vset + base;

                for (int c = 0; c < block_w; ++c) {
                    if (vrow[c] != 0) {
                        blocked = 1;
                        break;
                    }
                    sum += (long long)drow[c];
                }
            }

            if (blocked)
                continue;

            if (!found_block || sum < best_score) {
                best_score = sum;
                best_anchor = r0 * cols + c0;
                found_block = 1;
            }
        }
    }

    if (found_block)
        return best_anchor;

    int best_idx = -1;
    int best_val = 0;
    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        for (int c = 0; c < cols; ++c) {
            int idx = base + c;
            if (vset[idx] == 0 && (best_idx < 0 || mdist[idx] < best_val)) {
                best_val = mdist[idx];
                best_idx = idx;
            }
        }
    }

    return best_idx;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int select_next_block_anchor(const int *mdist, const unsigned char *vset, int rows, int cols, int block_h, int block_w)
{
    if (mdist == 0 || vset == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0)
        return -1;

    if (block_h > rows)
        block_h = rows;
    if (block_w > cols)
        block_w = cols;

    int best_anchor = -1;
    long long best_score = 0;
    int found_block = 0;

    for (int r0 = 0; r0 <= rows - block_h; ++r0) {
        for (int c0 = 0; c0 <= cols - block_w; ++c0) {
            long long sum = 0;
            int blocked = 0;

            for (int r = 0; r < block_h; ++r) {
                int base = (r0 + r) * cols + c0;
                const int *drow = mdist + base;
                const unsigned char *vrow = vset + base;

                int c = 0;
                while (c < block_w) {
                    size_t vl = __riscv_vsetvl_e8m1((size_t)(block_w - c));
                    vuint8m1_t vv = __riscv_vle8_v_u8m1(vrow + c, vl);
                    vbool8_t mnz = __riscv_vmsne_vx_u8m1_b8(vv, 0, vl);
                    if (__riscv_vfirst_m_b8(mnz, vl) >= 0) {
                        blocked = 1;
                        break;
                    }
                    c += (int)vl;
                }
                if (blocked)
                    break;

                size_t vl32 = __riscv_vsetvl_e32m1((size_t)block_w);
                size_t vl64 = __riscv_vsetvl_e64m2(vl32);
                vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vl64);

                c = 0;
                for (; c + (int)vl32 <= block_w; c += (int)vl32) {
                    (void)__riscv_vsetvl_e32m1(vl32);
                    vint32m1_t vd = __riscv_vle32_v_i32m1(drow + c, vl32);
                    vint64m2_t w = __riscv_vwadd_vx_i64m2(vd, 0, vl32);
                    (void)__riscv_vsetvl_e64m2(vl32);
                    vacc = __riscv_vadd_vv_i64m2(vacc, w, vl32);
                }

                long long tail = 0;
                for (; c < block_w; ++c) {
                    tail += (long long)drow[c];
                }

                (void)__riscv_vsetvl_e64m2(vl32);
                vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, vl64);
                vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vl64);
                long partial = 0;
                size_t vl1 = __riscv_vsetvl_e64m1(1);
                __riscv_vse64_v_i64m1(&partial, vred, vl1);

                sum += ((long long)partial + tail);
            }

            if (blocked)
                continue;

            if (!found_block || sum < best_score) {
                best_score = sum;
                best_anchor = r0 * cols + c0;
                found_block = 1;
            }
        }
    }

    if (found_block)
        return best_anchor;

    int best_idx = -1;
    int best_val = 0;
    for (int r = 0; r < rows; ++r) {
        int base = r * cols;
        for (int c = 0; c < cols; ++c) {
            int idx = base + c;
            if (vset[idx] == 0 && (best_idx < 0 || mdist[idx] < best_val)) {
                best_val = mdist[idx];
                best_idx = idx;
            }
        }
    }

    return best_idx;
}
