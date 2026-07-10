/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5180
 * Dataset record id: teacher::codenet_cd1d4c9d214f55d1_variant_b::grounded_direct_v1
 * sample_id: codenet_cd1d4c9d214f55d1_variant_b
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
long long build_blocked_neighborhood_prefix(int rows, int cols, const int src[rows][cols], long long dst[rows][cols]) {
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int br = 0; br < rows; br += 4) {
        int r_stop = br + 4;
        if (r_stop > rows) {
            r_stop = rows;
        }

        for (int bc = 0; bc < cols; bc += 4) {
            int c_stop = bc + 4;
            if (c_stop > cols) {
                c_stop = cols;
            }

            for (int r = br; r < r_stop; ++r) {
                for (int c = bc; c < c_stop; ++c) {
                    int neighborhood = src[r][c];
                    if (r > 0) {
                        neighborhood += src[r - 1][c];
                    }
                    if (r + 1 < rows) {
                        neighborhood += src[r + 1][c];
                    }
                    if (c > 0) {
                        neighborhood += src[r][c - 1];
                    }
                    if (c + 1 < cols) {
                        neighborhood += src[r][c + 1];
                    }

                    long long up = (r > 0) ? dst[r - 1][c] : 0;
                    long long left = (c > 0) ? dst[r][c - 1] : 0;
                    long long up_left = (r > 0 && c > 0) ? dst[r - 1][c - 1] : 0;

                    dst[r][c] = (long long)neighborhood + up + left - up_left;
                }
            }
        }
    }

    return dst[rows - 1][cols - 1];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long build_blocked_neighborhood_prefix(int rows, int cols, const int src[rows][cols], long long dst[rows][cols])
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        const int *row = src[r];
        const int *row_up = (r > 0) ? src[r - 1] : (const int *)0;
        const int *row_dn = (r + 1 < rows) ? src[r + 1] : (const int *)0;
        long long *out = dst[r];
        const long long *out_up = (r > 0) ? dst[r - 1] : (const long long *)0;

        {
            int neighborhood = row[0];
            if (row_up) {
                neighborhood += row_up[0];
            }
            if (row_dn) {
                neighborhood += row_dn[0];
            }
            if (cols > 1) {
                neighborhood += row[1];
            }

            long long up = out_up ? out_up[0] : 0;
            out[0] = (long long)neighborhood + up;
        }

        if (cols > 2) {
            int c = 1;
            int inner_end = cols - 1;
            long long left0 = out[0];

            while (c < inner_end) {
                size_t vl32 = __riscv_vsetvl_e32m1((size_t)(inner_end - c));

                vint32m1_t vneigh = __riscv_vle32_v_i32m1((const int32_t *)(row + c), vl32);
                if (row_up) {
                    vint32m1_t vup = __riscv_vle32_v_i32m1((const int32_t *)(row_up + c), vl32);
                    vneigh = __riscv_vadd_vv_i32m1(vneigh, vup, vl32);
                }
                if (row_dn) {
                    vint32m1_t vdn = __riscv_vle32_v_i32m1((const int32_t *)(row_dn + c), vl32);
                    vneigh = __riscv_vadd_vv_i32m1(vneigh, vdn, vl32);
                }

                vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)(row + c - 1), vl32);
                vint32m1_t vright = __riscv_vle32_v_i32m1((const int32_t *)(row + c + 1), vl32);
                vneigh = __riscv_vadd_vv_i32m1(vneigh, vleft, vl32);
                vneigh = __riscv_vadd_vv_i32m1(vneigh, vright, vl32);

                size_t vl64 = __riscv_vsetvl_e64m2(vl32);
                vint64m2_t vneigh64 = __riscv_vsext_vf2_i64m2(vneigh, vl64);

                vint64m2_t vdelta = vneigh64;
                if (out_up) {
                    vint64m2_t vup64 = __riscv_vle64_v_i64m2((const int64_t *)(out_up + c), vl64);
                    vint64m2_t vup_left64 = __riscv_vle64_v_i64m2((const int64_t *)(out_up + c - 1), vl64);
                    vdelta = __riscv_vadd_vv_i64m2(vdelta, vup64, vl64);
                    vdelta = __riscv_vsub_vv_i64m2(vdelta, vup_left64, vl64);
                }

                vint64m2_t vpref = vdelta;
                vint64m2_t vzero = __riscv_vmv_v_x_i64m2(0, vl64);
                for (size_t shift = 1; shift < vl64; shift <<= 1) {
                    vint64m2_t vsh = __riscv_vslideup_vx_i64m2(vzero, vpref, shift, vl64);
                    vpref = __riscv_vadd_vv_i64m2(vpref, vsh, vl64);
                }

                vpref = __riscv_vadd_vx_i64m2(vpref, left0, vl64);
                __riscv_vse64_v_i64m2((int64_t *)(out + c), vpref, vl64);

                left0 = out[c + (int)vl32 - 1];
                c += (int)vl32;
            }
        }

        if (cols > 1) {
            int c = cols - 1;
            int neighborhood = row[c];
            if (row_up) {
                neighborhood += row_up[c];
            }
            if (row_dn) {
                neighborhood += row_dn[c];
            }
            neighborhood += row[c - 1];

            long long up = out_up ? out_up[c] : 0;
            long long left = out[c - 1];
            long long up_left = out_up ? out_up[c - 1] : 0;
            out[c] = (long long)neighborhood + up + left - up_left;
        }
    }

    return dst[rows - 1][cols - 1];
}
