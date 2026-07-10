/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3723
 * Dataset record id: teacher::codenet_8f19029b4b6e5ecd_variant_b::grounded_direct_v1
 * sample_id: codenet_8f19029b4b6e5ecd_variant_b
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
void block_neighborhood_mark_and_row_prefix(const int *mat, int rows, int cols, int radius, int threshold, unsigned char *flag, int *prefix) {
    if (!mat || !flag || !prefix || rows <= 0 || cols <= 0 || radius < 0) return;

    int tile_r = 0;
    while (tile_r < rows) {
        int r_end = tile_r + 8;
        if (r_end > rows) r_end = rows;

        int tile_c = 0;
        while (tile_c < cols) {
            int c_end = tile_c + 8;
            if (c_end > cols) c_end = cols;

            int r = tile_r;
            while (r < r_end) {
                int c = tile_c;
                while (c < c_end) {
                    int r0 = r - radius;
                    int r1 = r + radius;
                    int c0 = c - radius;
                    int c1 = c + radius;
                    if (r0 < 0) r0 = 0;
                    if (c0 < 0) c0 = 0;
                    if (r1 >= rows) r1 = rows - 1;
                    if (c1 >= cols) c1 = cols - 1;

                    long long sum = 0;
                    int cnt = 0;
                    int rr = r0;
                    while (rr <= r1) {
                        int base = rr * cols;
                        int cc = c0;
                        while (cc <= c1) {
                            sum += mat[base + cc];
                            cnt++;
                            cc++;
                        }
                        rr++;
                    }

                    int idx = r * cols + c;
                    flag[idx] = (sum >= (long long)threshold * cnt) ? 1u : 0u;
                    c++;
                }
                r++;
            }

            tile_c += 8;
        }

        tile_r += 8;
    }

    int r = 0;
    while (r < rows) {
        int base = r * cols;
        int c = 0;
        int running = 0;
        while (c < cols) {
            running += (int)flag[base + c];
            prefix[base + c] = running;
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void block_neighborhood_mark_and_row_prefix(const int *mat, int rows, int cols, int radius, int threshold, unsigned char *flag, int *prefix)
{
    if (!mat || !flag || !prefix || rows <= 0 || cols <= 0 || radius < 0) return;

    int tile_r = 0;
    while (tile_r < rows) {
        int r_end = tile_r + 8;
        if (r_end > rows) r_end = rows;

        int tile_c = 0;
        while (tile_c < cols) {
            int c_end = tile_c + 8;
            if (c_end > cols) c_end = cols;

            int r = tile_r;
            while (r < r_end) {
                int c = tile_c;
                while (c < c_end) {
                    int r0 = r - radius;
                    int r1 = r + radius;
                    int c0 = c - radius;
                    int c1 = c + radius;
                    if (r0 < 0) r0 = 0;
                    if (c0 < 0) c0 = 0;
                    if (r1 >= rows) r1 = rows - 1;
                    if (c1 >= cols) c1 = cols - 1;

                    long long sum = 0;
                    int rr = r0;
                    int cnt = (r1 - r0 + 1) * (c1 - c0 + 1);

                    while (rr <= r1) {
                        int base = rr * cols;
                        int cc = c0;
                        int rem_total = c1 - c0 + 1;
                        int rem = rem_total;

                        size_t vl_acc = __riscv_vsetvl_e64m2((size_t)rem_total);
                        vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vl_acc);

                        while (rem > 0) {
                            size_t vl32 = __riscv_vsetvl_e32m1((size_t)rem);
                            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(mat + base + cc), vl32);

                            size_t vl64 = __riscv_vsetvl_e64m2(vl32);
                            vint64m2_t v64 = __riscv_vwadd_vx_i64m2(v, 0, vl64);
                            vsum = __riscv_vadd_vv_i64m2(vsum, v64, vl64);

                            cc += (int)vl32;
                            rem -= (int)vl32;
                        }

                        vl_acc = __riscv_vsetvl_e64m2((size_t)rem_total);
                        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
                        vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero, vl_acc);
                        int64_t lane0 = 0;
                        __riscv_vse64_v_i64m1(&lane0, vred, 1);
                        sum += (long long)lane0;
                        rr++;
                    }

                    {
                        int idx = r * cols + c;
                        flag[idx] = (sum >= (long long)threshold * (long long)cnt) ? 1u : 0u;
                    }
                    c++;
                }
                r++;
            }

            tile_c += 8;
        }

        tile_r += 8;
    }

    {
        int r = 0;
        while (r < rows) {
            int base = r * cols;
            int c = 0;
            int running = 0;
            while (c < cols) {
                running += (int)flag[base + c];
                prefix[base + c] = running;
                c++;
            }
            r++;
        }
    }
}
