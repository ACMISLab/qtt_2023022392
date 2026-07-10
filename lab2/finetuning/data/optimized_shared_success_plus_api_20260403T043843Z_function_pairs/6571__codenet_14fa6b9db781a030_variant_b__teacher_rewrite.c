/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6571
 * Dataset record id: teacher::codenet_14fa6b9db781a030_variant_b::typed_lane_retry_v1
 * sample_id: codenet_14fa6b9db781a030_variant_b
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
void count_block_hits_blows(const int *target, const int *guess, int rows, int cols, int block_h, int block_w, int *hit_num, int *blow_num) {
    int hit = 0;
    int blow = 0;

    if (hit_num == 0 || blow_num == 0) {
        return;
    }
    if (target == 0 || guess == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        *hit_num = 0;
        *blow_num = 0;
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            int v = target[idx];

            if (v == guess[idx]) {
                ++hit;
                continue;
            }

            int r0 = (r / block_h) * block_h;
            int c0 = (c / block_w) * block_w;
            int r1 = r0 + block_h;
            int c1 = c0 + block_w;
            if (r1 > rows) r1 = rows;
            if (c1 > cols) c1 = cols;

            int found = 0;
            for (int rr = r0; rr < r1 && !found; ++rr) {
                for (int cc = c0; cc < c1; ++cc) {
                    int j = rr * cols + cc;
                    if (j != idx && guess[j] == v) {
                        found = 1;
                        break;
                    }
                }
            }

            if (found) {
                ++blow;
            }
        }
    }

    *hit_num = hit;
    *blow_num = blow;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void count_block_hits_blows(const int *target, const int *guess, int rows, int cols, int block_h, int block_w, int *hit_num, int *blow_num)
{
    int hit = 0;
    int blow = 0;

    if (hit_num == 0 || blow_num == 0) {
        return;
    }
    if (target == 0 || guess == 0 || rows <= 0 || cols <= 0 || block_h <= 0 || block_w <= 0) {
        *hit_num = 0;
        *blow_num = 0;
        return;
    }

    for (int r = 0; r < rows; ++r) {
        const int row_base = r * cols;
        const int r0 = (r / block_h) * block_h;
        int r1 = r0 + block_h;
        if (r1 > rows) {
            r1 = rows;
        }

        for (int c = 0; c < cols; ++c) {
            const int idx = row_base + c;
            const int v = target[idx];
            const int g = guess[idx];

            if (v == g) {
                ++hit;
                continue;
            }

            const int c0 = (c / block_w) * block_w;
            int c1 = c0 + block_w;
            if (c1 > cols) {
                c1 = cols;
            }

            int found = 0;
            for (int rr = r0; rr < r1 && !found; ++rr) {
                const int32_t *gptr = (const int32_t *)(guess + rr * cols + c0);
                int remaining = c1 - c0;

                while (remaining > 0) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                    vint32m1_t vg = __riscv_vle32_v_i32m1(gptr, vl);
                    vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vg, v, vl);
                    if (__riscv_vcpop_m_b32(m, vl) != 0) {
                        found = 1;
                        break;
                    }
                    gptr += vl;
                    remaining -= (int)vl;
                }
            }

            if (found) {
                ++blow;
            }
        }
    }

    *hit_num = hit;
    *blow_num = blow;
}
