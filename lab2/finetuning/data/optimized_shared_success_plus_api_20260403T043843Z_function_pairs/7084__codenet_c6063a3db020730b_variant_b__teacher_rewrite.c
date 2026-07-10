/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7084
 * Dataset record id: teacher::codenet_c6063a3db020730b_variant_b::grounded_direct_v1
 * sample_id: codenet_c6063a3db020730b_variant_b
 * split: val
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
long long matrix_neighbor_block_mod(const int *mat, int rows, int cols, int stride, long long mod)
{
    if (mat == 0 || rows <= 0 || cols <= 0 || stride < cols || mod <= 0) {
        return 0;
    }

    long long res = 0;

    for (int br = 0; br < rows; br += 2) {
        for (int bc = 0; bc < cols; bc += 3) {
            long long block_code = 0;
            int r_end = br + 2;
            int c_end = bc + 3;

            if (r_end > rows) {
                r_end = rows;
            }
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                const int *row = mat + r * stride;
                const int *next_row = (r + 1 < rows) ? (mat + (r + 1) * stride) : row;

                for (int c = bc; c < c_end; ++c) {
                    int center = row[c];
                    int right = (c + 1 < cols) ? row[c + 1] : center;
                    int down = next_row[c];
                    int diag = (c + 1 < cols) ? next_row[c + 1] : down;

                    int mixed = center + right + down + diag;
                    int digit = mixed % 10;
                    if (digit < 0) {
                        digit += 10;
                    }

                    block_code = (block_code * 10 + digit) % mod;
                }
            }

            res = (res * 10 + block_code) % mod;
        }
    }

    return res;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long matrix_neighbor_block_mod(const int *mat, int rows, int cols, int stride, long long mod)
{
    if (mat == 0 || rows <= 0 || cols <= 0 || stride < cols || mod <= 0) {
        return 0;
    }

    if (mod == 1) {
        return 0;
    }

    const int block_count = (cols + 2) / 3;
    const int full_blocks = cols / 3;
    const int rem_cols = cols - full_blocks * 3;

    int vec_blocks = full_blocks;
    if (rem_cols == 0 && vec_blocks > 0) {
        // Avoid the last full block where c+1 is out-of-bounds at (bc+2).
        vec_blocks -= 1;
    }

    long long pow10_blocks = 1 % mod;
    for (int i = 0; i < block_count; ++i) {
        pow10_blocks = (long long)(((__int128)pow10_blocks * 10) % mod);
    }

    long weights[block_count];
    long w = (long)(1 % mod);
    for (int i = block_count - 1; i >= 0; --i) {
        weights[i] = w;
        w = (long)(((__int128)w * 10) % mod);
    }

    long long res = 0;

    for (int br = 0; br < rows; br += 2) {
        int r_end = br + 2;
        if (r_end > rows) {
            r_end = rows;
        }

        long long tail_sum = 0;
        for (int blk = vec_blocks; blk < block_count; ++blk) {
            const int bc = blk * 3;
            int c_end = bc + 3;
            if (c_end > cols) {
                c_end = cols;
            }
            long long block_code = 0;

            for (int r = br; r < r_end; ++r) {
                const int *row = mat + r * stride;
                const int *next_row = (r + 1 < rows) ? (mat + (r + 1) * stride) : row;

                for (int c = bc; c < c_end; ++c) {
                    int center = row[c];
                    int right = (c + 1 < cols) ? row[c + 1] : center;
                    int down = next_row[c];
                    int diag = (c + 1 < cols) ? next_row[c + 1] : down;

                    int mixed = center + right + down + diag;
                    int digit = mixed % 10;
                    if (digit < 0) {
                        digit += 10;
                    }
                    block_code = (long long)(((__int128)block_code * 10 + digit) % mod);
                }
            }

            tail_sum = (long long)((tail_sum + (__int128)block_code * (long long)weights[blk]) % mod);
        }

        long long vec_sum = 0;
        if (vec_blocks > 0) {
            size_t vlmax = __riscv_vsetvl_e64m2((size_t)vec_blocks);
            vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

            for (int b = 0; b < vec_blocks; ) {
                size_t vl = __riscv_vsetvl_e64m2((size_t)(vec_blocks - b));
                vint64m2_t vcode = __riscv_vmv_v_x_i64m2(0, vl);

                for (int r = br; r < r_end; ++r) {
                    const int *row = mat + r * stride;
                    const int *next_row = (r + 1 < rows) ? (mat + (r + 1) * stride) : row;

                    vint32m1_t r0 = __riscv_vlse32_v_i32m1(row + b * 3 + 0, 12, vl);
                    vint32m1_t r1 = __riscv_vlse32_v_i32m1(row + b * 3 + 1, 12, vl);
                    vint32m1_t r2 = __riscv_vlse32_v_i32m1(row + b * 3 + 2, 12, vl);
                    vint32m1_t r3 = __riscv_vlse32_v_i32m1(row + b * 3 + 3, 12, vl);

                    vint32m1_t d0 = __riscv_vlse32_v_i32m1(next_row + b * 3 + 0, 12, vl);
                    vint32m1_t d1 = __riscv_vlse32_v_i32m1(next_row + b * 3 + 1, 12, vl);
                    vint32m1_t d2 = __riscv_vlse32_v_i32m1(next_row + b * 3 + 2, 12, vl);
                    vint32m1_t d3 = __riscv_vlse32_v_i32m1(next_row + b * 3 + 3, 12, vl);

                    // o = 0
                    vint32m1_t m0 = __riscv_vadd_vv_i32m1(r0, r1, vl);
                    vint32m1_t m1 = __riscv_vadd_vv_i32m1(d0, d1, vl);
                    vint32m1_t mx = __riscv_vadd_vv_i32m1(m0, m1, vl);
                    vint32m1_t vdig = __riscv_vrem_vx_i32m1(mx, 10, vl);
                    vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vdig, 0, vl);
                    vint32m1_t vdigp = __riscv_vadd_vx_i32m1(vdig, 10, vl);
                    vdig = __riscv_vmerge_vvm_i32m1(vdig, vdigp, mneg, vl);
                    vint64m2_t vdig64 = __riscv_vsext_vf2_i64m2(vdig, vl);
                    vint64m2_t vcode_mul = __riscv_vmul_vx_i64m2(vcode, 10, vl);
                    vint64m2_t vcode_add = __riscv_vadd_vv_i64m2(vcode_mul, vdig64, vl);
                    vcode = __riscv_vrem_vx_i64m2(vcode_add, (long)mod, vl);

                    // o = 1
                    m0 = __riscv_vadd_vv_i32m1(r1, r2, vl);
                    m1 = __riscv_vadd_vv_i32m1(d1, d2, vl);
                    mx = __riscv_vadd_vv_i32m1(m0, m1, vl);
                    vdig = __riscv_vrem_vx_i32m1(mx, 10, vl);
                    mneg = __riscv_vmslt_vx_i32m1_b32(vdig, 0, vl);
                    vdigp = __riscv_vadd_vx_i32m1(vdig, 10, vl);
                    vdig = __riscv_vmerge_vvm_i32m1(vdig, vdigp, mneg, vl);
                    vdig64 = __riscv_vsext_vf2_i64m2(vdig, vl);
                    vcode_mul = __riscv_vmul_vx_i64m2(vcode, 10, vl);
                    vcode_add = __riscv_vadd_vv_i64m2(vcode_mul, vdig64, vl);
                    vcode = __riscv_vrem_vx_i64m2(vcode_add, (long)mod, vl);

                    // o = 2
                    m0 = __riscv_vadd_vv_i32m1(r2, r3, vl);
                    m1 = __riscv_vadd_vv_i32m1(d2, d3, vl);
                    mx = __riscv_vadd_vv_i32m1(m0, m1, vl);
                    vdig = __riscv_vrem_vx_i32m1(mx, 10, vl);
                    mneg = __riscv_vmslt_vx_i32m1_b32(vdig, 0, vl);
                    vdigp = __riscv_vadd_vx_i32m1(vdig, 10, vl);
                    vdig = __riscv_vmerge_vvm_i32m1(vdig, vdigp, mneg, vl);
                    vdig64 = __riscv_vsext_vf2_i64m2(vdig, vl);
                    vcode_mul = __riscv_vmul_vx_i64m2(vcode, 10, vl);
                    vcode_add = __riscv_vadd_vv_i64m2(vcode_mul, vdig64, vl);
                    vcode = __riscv_vrem_vx_i64m2(vcode_add, (long)mod, vl);
                }

                vint64m2_t vweight = __riscv_vle64_v_i64m2((const long *)(weights + b), vl);
                vint64m2_t vprod = __riscv_vmul_vv_i64m2(vcode, vweight, vl);
                vacc = __riscv_vadd_vv_i64m2(vacc, vprod, vl);
                vacc = __riscv_vrem_vx_i64m2(vacc, (long)mod, vl);

                b += (int)vl;
            }

            (void)__riscv_vsetvl_e64m2(vlmax);
            vint64m1_t vinit = __riscv_vmv_v_x_i64m1(0, 1);
            vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vinit, vlmax);
            long tmp = 0;
            __riscv_vse64_v_i64m1(&tmp, vsum, 1);
            vec_sum = (long long)tmp;
            vec_sum %= mod;
            if (vec_sum < 0) {
                vec_sum += mod;
            }
        }

        long long br_val = (vec_sum + tail_sum) % mod;
        if (br_val < 0) {
            br_val += mod;
        }

        res = (long long)((((__int128)res * pow10_blocks) + br_val) % mod);
        if (res < 0) {
            res += mod;
        }
    }

    return res;
}
