/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2067
 * Dataset record id: teacher::codenet_4a51112f75c343e3_variant_b::grounded_direct_v1
 * sample_id: codenet_4a51112f75c343e3_variant_b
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
void block_weighted_stencil(int rows, int cols, int mod, const int input[rows][cols], int output[rows][cols]) {
    if (rows <= 0 || cols <= 0 || mod <= 1) {
        return;
    }

    int span = rows + cols;
    long long fac[rows + cols + 1];
    long long finv[rows + cols + 1];
    long long inv[rows + cols + 1];

    fac[0] = 1;
    finv[0] = 1;
    inv[0] = 0;
    fac[1] = 1;
    finv[1] = 1;
    inv[1] = 1;

    for (int i = 2; i <= span; ++i) {
        fac[i] = (fac[i - 1] * i) % mod;
        inv[i] = (mod - (inv[mod % i] * (mod / i)) % mod) % mod;
        finv[i] = (finv[i - 1] * inv[i]) % mod;
    }

    const int block = 4;
    for (int br = 0; br < rows; br += block) {
        int r_end = br + block;
        if (r_end > rows) {
            r_end = rows;
        }

        for (int bc = 0; bc < cols; bc += block) {
            int c_end = bc + block;
            if (c_end > cols) {
                c_end = cols;
            }

            for (int r = br; r < r_end; ++r) {
                for (int c = bc; c < c_end; ++c) {
                    long long acc = 0;

                    int r0 = (r > 0) ? (r - 1) : r;
                    int r1 = (r + 1 < rows) ? (r + 1) : r;
                    int c0 = (c > 0) ? (c - 1) : c;
                    int c1 = (c + 1 < cols) ? (c + 1) : c;

                    for (int rr = r0; rr <= r1; ++rr) {
                        int dr = (rr > r) ? (rr - r) : (r - rr);
                        for (int cc = c0; cc <= c1; ++cc) {
                            int dc = (cc > c) ? (cc - c) : (c - cc);
                            int d = dr + dc;

                            long long w = fac[d];
                            w = (w * finv[dr]) % mod;
                            w = (w * finv[dc]) % mod;
                            if (rr == r && cc == c) {
                                w = (w * (1 + inv[2])) % mod;
                            }

                            long long v = input[rr][cc] % mod;
                            if (v < 0) {
                                v += mod;
                            }

                            acc += (w * v) % mod;
                            acc %= mod;
                        }
                    }

                    output[r][c] = (int)acc;
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void block_weighted_stencil(int rows, int cols, int mod, const int input[rows][cols], int output[rows][cols])
{
    if (rows <= 0 || cols <= 0 || mod <= 1) {
        return;
    }

    long long inv_mod2 = (mod & 1) ? 1 : 0;
    long long inv2 = (mod - (inv_mod2 * (mod / 2)) % mod) % mod;
    int center_mul = (int)((1 + inv2) % mod);
    int diag_mul = mod == 0 ? 0 : (2 % mod);
    int64_t mod_l = (int64_t)mod;

    if (rows <= 2 || cols <= 2) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                long long acc = 0;
                int r0 = (r > 0) ? (r - 1) : r;
                int r1 = (r + 1 < rows) ? (r + 1) : r;
                int c0 = (c > 0) ? (c - 1) : c;
                int c1 = (c + 1 < cols) ? (c + 1) : c;

                for (int rr = r0; rr <= r1; ++rr) {
                    int dr = (rr > r) ? (rr - r) : (r - rr);
                    for (int cc = c0; cc <= c1; ++cc) {
                        int dc = (cc > c) ? (cc - c) : (c - cc);
                        long long w = (dr == 1 && dc == 1) ? diag_mul : 1;
                        if (rr == r && cc == c) {
                            w = (w * center_mul) % mod;
                        }

                        long long v = input[rr][cc] % mod;
                        if (v < 0) {
                            v += mod;
                        }

                        acc += (w * v) % mod;
                        acc %= mod;
                    }
                }
                output[r][c] = (int)acc;
            }
        }
        return;
    }

    for (int c = 0; c < cols; ++c) {
        for (int r_edge = 0; r_edge <= 1; ++r_edge) {
            int r = (r_edge == 0) ? 0 : (rows - 1);
            long long acc = 0;
            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;

            for (int rr = r0; rr <= r1; ++rr) {
                int dr = (rr > r) ? (rr - r) : (r - rr);
                for (int cc = c0; cc <= c1; ++cc) {
                    int dc = (cc > c) ? (cc - c) : (c - cc);
                    long long w = (dr == 1 && dc == 1) ? diag_mul : 1;
                    if (rr == r && cc == c) {
                        w = (w * center_mul) % mod;
                    }

                    long long v = input[rr][cc] % mod;
                    if (v < 0) {
                        v += mod;
                    }

                    acc += (w * v) % mod;
                    acc %= mod;
                }
            }
            output[r][c] = (int)acc;
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        for (int c_edge = 0; c_edge <= 1; ++c_edge) {
            int c = (c_edge == 0) ? 0 : (cols - 1);
            long long acc = 0;
            int r0 = r - 1;
            int r1 = r + 1;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;

            for (int rr = r0; rr <= r1; ++rr) {
                int dr = (rr > r) ? (rr - r) : (r - rr);
                for (int cc = c0; cc <= c1; ++cc) {
                    int dc = (cc > c) ? (cc - c) : (c - cc);
                    long long w = (dr == 1 && dc == 1) ? diag_mul : 1;
                    if (rr == r && cc == c) {
                        w = (w * center_mul) % mod;
                    }

                    long long v = input[rr][cc] % mod;
                    if (v < 0) {
                        v += mod;
                    }

                    acc += (w * v) % mod;
                    acc %= mod;
                }
            }
            output[r][c] = (int)acc;
        }

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

            vint32m1_t v00 = __riscv_vle32_v_i32m1((const int32_t *)&input[r - 1][c - 1], vl);
            vint32m1_t v01 = __riscv_vle32_v_i32m1((const int32_t *)&input[r - 1][c], vl);
            vint32m1_t v02 = __riscv_vle32_v_i32m1((const int32_t *)&input[r - 1][c + 1], vl);
            vint32m1_t v10 = __riscv_vle32_v_i32m1((const int32_t *)&input[r][c - 1], vl);
            vint32m1_t v11 = __riscv_vle32_v_i32m1((const int32_t *)&input[r][c], vl);
            vint32m1_t v12 = __riscv_vle32_v_i32m1((const int32_t *)&input[r][c + 1], vl);
            vint32m1_t v20 = __riscv_vle32_v_i32m1((const int32_t *)&input[r + 1][c - 1], vl);
            vint32m1_t v21 = __riscv_vle32_v_i32m1((const int32_t *)&input[r + 1][c], vl);
            vint32m1_t v22 = __riscv_vle32_v_i32m1((const int32_t *)&input[r + 1][c + 1], vl);

            v00 = __riscv_vrem_vx_i32m1(v00, mod, vl);
            v01 = __riscv_vrem_vx_i32m1(v01, mod, vl);
            v02 = __riscv_vrem_vx_i32m1(v02, mod, vl);
            v10 = __riscv_vrem_vx_i32m1(v10, mod, vl);
            v11 = __riscv_vrem_vx_i32m1(v11, mod, vl);
            v12 = __riscv_vrem_vx_i32m1(v12, mod, vl);
            v20 = __riscv_vrem_vx_i32m1(v20, mod, vl);
            v21 = __riscv_vrem_vx_i32m1(v21, mod, vl);
            v22 = __riscv_vrem_vx_i32m1(v22, mod, vl);

            vbool32_t mneg;
            vint32m1_t vtmp;

            mneg = __riscv_vmslt_vx_i32m1_b32(v00, 0, vl);
            vtmp = __riscv_vadd_vx_i32m1(v00, mod, vl);
            v00 = __riscv_vmerge_vvm_i32m1(v00, vtmp, mneg, vl);

            mneg = __riscv_vmslt_vx_i32m1_b32(v01, 0, vl);
            vtmp = __riscv_vadd_vx_i32m1(v01, mod, vl);
            v01 = __riscv_vmerge_vvm_i32m1(v01, vtmp, mneg, vl);

            mneg = __riscv_vmslt_vx_i32m1_b32(v02, 0, vl);
            vtmp = __riscv_vadd_vx_i32m1(v02, mod, vl);
            v02 = __riscv_vmerge_vvm_i32m1(v02, vtmp, mneg, vl);

            mneg = __riscv_vmslt_vx_i32m1_b32(v10, 0, vl);
            vtmp = __riscv_vadd_vx_i32m1(v10, mod, vl);
            v10 = __riscv_vmerge_vvm_i32m1(v10, vtmp, mneg, vl);

            mneg = __riscv_vmslt_vx_i32m1_b32(v11, 0, vl);
            vtmp = __riscv_vadd_vx_i32m1(v11, mod, vl);
            v11 = __riscv_vmerge_vvm_i32m1(v11, vtmp, mneg, vl);

            mneg = __riscv_vmslt_vx_i32m1_b32(v12, 0, vl);
            vtmp = __riscv_vadd_vx_i32m1(v12, mod, vl);
            v12 = __riscv_vmerge_vvm_i32m1(v12, vtmp, mneg, vl);

            mneg = __riscv_vmslt_vx_i32m1_b32(v20, 0, vl);
            vtmp = __riscv_vadd_vx_i32m1(v20, mod, vl);
            v20 = __riscv_vmerge_vvm_i32m1(v20, vtmp, mneg, vl);

            mneg = __riscv_vmslt_vx_i32m1_b32(v21, 0, vl);
            vtmp = __riscv_vadd_vx_i32m1(v21, mod, vl);
            v21 = __riscv_vmerge_vvm_i32m1(v21, vtmp, mneg, vl);

            mneg = __riscv_vmslt_vx_i32m1_b32(v22, 0, vl);
            vtmp = __riscv_vadd_vx_i32m1(v22, mod, vl);
            v22 = __riscv_vmerge_vvm_i32m1(v22, vtmp, mneg, vl);

            vint64m2_t acc = __riscv_vmv_v_x_i64m2(0, vl);
            acc = __riscv_vwmacc_vx_i64m2(acc, (int32_t)diag_mul, v00, vl);
            acc = __riscv_vwmacc_vx_i64m2(acc, 1, v01, vl);
            acc = __riscv_vwmacc_vx_i64m2(acc, (int32_t)diag_mul, v02, vl);
            acc = __riscv_vwmacc_vx_i64m2(acc, 1, v10, vl);
            acc = __riscv_vwmacc_vx_i64m2(acc, (int32_t)center_mul, v11, vl);
            acc = __riscv_vwmacc_vx_i64m2(acc, 1, v12, vl);
            acc = __riscv_vwmacc_vx_i64m2(acc, (int32_t)diag_mul, v20, vl);
            acc = __riscv_vwmacc_vx_i64m2(acc, 1, v21, vl);
            acc = __riscv_vwmacc_vx_i64m2(acc, (int32_t)diag_mul, v22, vl);

            acc = __riscv_vrem_vx_i64m2(acc, mod_l, vl);
            vint32m1_t vout = __riscv_vnclip_wx_i32m1(acc, 0, 0, vl);
            __riscv_vse32_v_i32m1((int32_t *)&output[r][c], vout, vl);

            c += (int)vl;
        }
    }
}
