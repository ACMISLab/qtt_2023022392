/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3775
 * Dataset record id: teacher::codenet_911d1f4632afdcd6_variant_b::grounded_direct_v1
 * sample_id: codenet_911d1f4632afdcd6_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
void block_neighborhood_factor_score(int rows, int cols, const int src[rows][cols], int block, long long dst[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int bs = block > 0 ? block : 1;
    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int block_r0 = (r / bs) * bs;
            int block_c0 = (c / bs) * bs;
            int block_r1 = block_r0 + bs;
            int block_c1 = block_c0 + bs;

            if (block_r1 > rows) block_r1 = rows;
            if (block_c1 > cols) block_c1 = cols;

            long long local_sum = 0;
            int count = 0;

            int rr = r - 1;
            while (rr <= r + 1) {
                int cc = c - 1;
                while (cc <= c + 1) {
                    if (rr >= block_r0 && rr < block_r1 && cc >= block_c0 && cc < block_c1) {
                        local_sum += (long long)src[rr][cc];
                        count++;
                    }
                    cc++;
                }
                rr++;
            }

            long long scale = 1;
            int k = count;
            while (k > 1) {
                scale *= (long long)k;
                k--;
            }

            dst[r][c] = local_sum * scale;
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void block_neighborhood_factor_score(int rows, int cols, const int src[rows][cols], int block, long long dst[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int bs = block > 0 ? block : 1;
    static const long long fact[10] = {1LL, 1LL, 2LL, 6LL, 24LL, 120LL, 720LL, 5040LL, 40320LL, 362880LL};

    for (int r = 0; r < rows; ++r) {
        int block_r0 = (r / bs) * bs;
        int block_r1 = block_r0 + bs;
        if (block_r1 > rows) block_r1 = rows;

        int rr0 = r - 1;
        int rr1 = r + 1;
        if (rr0 < block_r0) rr0 = block_r0;
        if (rr1 >= block_r1) rr1 = block_r1 - 1;
        int row_count = rr1 - rr0 + 1;

        for (int block_c0 = 0; block_c0 < cols; block_c0 += bs) {
            int block_c1 = block_c0 + bs;
            if (block_c1 > cols) block_c1 = cols;
            int width = block_c1 - block_c0;

            {
                int c = block_c0;
                long long local_sum = 0;
                int count = 0;
                for (int rr = r - 1; rr <= r + 1; ++rr) {
                    for (int cc = c - 1; cc <= c + 1; ++cc) {
                        if (rr >= block_r0 && rr < block_r1 && cc >= block_c0 && cc < block_c1) {
                            local_sum += (long long)src[rr][cc];
                            ++count;
                        }
                    }
                }
                dst[r][c] = local_sum * fact[count];
            }

            if (width > 2) {
                int interior_count = row_count * 3;
                long long interior_scale = fact[interior_count];

                int c = block_c0 + 1;
                int interior_end = block_c1 - 1;
                while (c < interior_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));
                    vint64m2_t vsum64 = __riscv_vmv_v_x_i64m2(0, vl);

                    for (int rr = rr0; rr <= rr1; ++rr) {
                        const int32_t *base = (const int32_t *)&src[rr][c - 1];
                        vint32m1_t vleft = __riscv_vle32_v_i32m1(base + 0, vl);
                        vint32m1_t vmid = __riscv_vle32_v_i32m1(base + 1, vl);
                        vint32m1_t vright = __riscv_vle32_v_i32m1(base + 2, vl);

                        vint64m2_t vrow64 = __riscv_vwadd_vv_i64m2(vleft, vmid, vl);
                        vrow64 = __riscv_vadd_vv_i64m2(vrow64, __riscv_vsext_vf2_i64m2(vright, vl), vl);
                        vsum64 = __riscv_vadd_vv_i64m2(vsum64, vrow64, vl);
                    }

                    vint64m2_t vout = __riscv_vmul_vx_i64m2(vsum64, (int64_t)interior_scale, vl);
                    __riscv_vse64_v_i64m2((int64_t *)&dst[r][c], vout, vl);
                    c += (int)vl;
                }
            }

            if (width > 1) {
                int c = block_c1 - 1;
                long long local_sum = 0;
                int count = 0;
                for (int rr = r - 1; rr <= r + 1; ++rr) {
                    for (int cc = c - 1; cc <= c + 1; ++cc) {
                        if (rr >= block_r0 && rr < block_r1 && cc >= block_c0 && cc < block_c1) {
                            local_sum += (long long)src[rr][cc];
                            ++count;
                        }
                    }
                }
                dst[r][c] = local_sum * fact[count];
            }
        }
    }
}
