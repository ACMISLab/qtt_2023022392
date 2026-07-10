/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3345
 * Dataset record id: teacher::codenet_7f55d5868dfe8963_variant_b::grounded_direct_v1
 * sample_id: codenet_7f55d5868dfe8963_variant_b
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
int collect_tile_signatures(const int *matrix, int rows, int cols, int tile_h, int tile_w, int *signatures, int max_signatures)
{
    if (matrix == 0 || signatures == 0 || rows <= 0 || cols <= 0 || tile_h <= 0 || tile_w <= 0 || max_signatures <= 0) {
        return 0;
    }

    int sig_count = 0;

    for (int br = 0; br < rows; br += tile_h) {
        for (int bc = 0; bc < cols; bc += tile_w) {
            int states[128];
            int sc = 0;

            for (int r = br; r < br + tile_h && r < rows; ++r) {
                const int *row = matrix + r * cols;
                for (int c = bc; c < bc + tile_w && c < cols; ++c) {
                    int v = row[c];
                    if (r > 0) v += matrix[(r - 1) * cols + c];
                    if (r + 1 < rows) v += matrix[(r + 1) * cols + c];
                    if (c > 0) v += row[c - 1];
                    if (c + 1 < cols) v += row[c + 1];

                    int found = 0;
                    for (int j = 0; j < sc; ++j) {
                        if (states[j] == v) {
                            found = 1;
                            break;
                        }
                    }

                    if (!found && sc < 128) {
                        states[sc++] = v;
                    }
                }
            }

            int signature = 0;
            for (int j = 0; j < sc; ++j) {
                signature += states[j] * (j + 1);
            }

            int exists = 0;
            for (int j = 0; j < sig_count; ++j) {
                if (signatures[j] == signature) {
                    exists = 1;
                    break;
                }
            }

            if (!exists) {
                if (sig_count >= max_signatures) {
                    return sig_count;
                }
                signatures[sig_count++] = signature;
            }
        }
    }

    return sig_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_tile_signatures(const int *matrix, int rows, int cols, int tile_h, int tile_w, int *signatures, int max_signatures)
{
    if (matrix == 0 || signatures == 0 || rows <= 0 || cols <= 0 || tile_h <= 0 || tile_w <= 0 || max_signatures <= 0) {
        return 0;
    }

    static const int idx_weights[128] = {
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29,
        30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56,
        57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83,
        84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108,
        109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128
    };

    int sig_count = 0;

    for (int br = 0; br < rows; br += tile_h) {
        int br_end = br + tile_h;
        if (br_end > rows) {
            br_end = rows;
        }
        for (int bc = 0; bc < cols; bc += tile_w) {
            int bc_end = bc + tile_w;
            if (bc_end > cols) {
                bc_end = cols;
            }

            int states[128];
            int sc = 0;

            for (int r = br; r < br_end; ++r) {
                const int *row = matrix + (ptrdiff_t)r * (ptrdiff_t)cols;
                for (int c = bc; c < bc_end; ++c) {
                    int v = row[c];
                    if (r > 0) {
                        v += matrix[(ptrdiff_t)(r - 1) * (ptrdiff_t)cols + c];
                    }
                    if (r + 1 < rows) {
                        v += matrix[(ptrdiff_t)(r + 1) * (ptrdiff_t)cols + c];
                    }
                    if (c > 0) {
                        v += row[c - 1];
                    }
                    if (c + 1 < cols) {
                        v += row[c + 1];
                    }

                    int found = 0;
                    for (int j = 0; j < sc;) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(sc - j));
                        vint32m1_t vs = __riscv_vle32_v_i32m1((const int32_t *)(states + j), vl);
                        vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vs, v, vl);
                        if (__riscv_vcpop_m_b32(m, vl) != 0) {
                            found = 1;
                            break;
                        }
                        j += (int)vl;
                    }

                    if (!found && sc < 128) {
                        states[sc++] = v;
                    }
                }
            }

            int signature = 0;
            if (sc != 0) {
                size_t vlmax = __riscv_vsetvl_e64m2((size_t)sc);
                vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

                for (int j = 0; j < sc;) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(sc - j));
                    vint32m1_t vs = __riscv_vle32_v_i32m1((const int32_t *)(states + j), vl);
                    vint32m1_t vw = __riscv_vle32_v_i32m1((const int32_t *)(idx_weights + j), vl);
                    vint64m2_t prod = __riscv_vwmul_vv_i64m2(vs, vw, vl);
                    vacc = __riscv_vadd_vv_i64m2(vacc, prod, vl);
                    j += (int)vl;
                }

                vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
                vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
                signature = (int)__riscv_vmv_x_s_i64m1_i64(vred);
            }

            int exists = 0;
            for (int j = 0; j < sig_count;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(sig_count - j));
                vint32m1_t vs = __riscv_vle32_v_i32m1((const int32_t *)(signatures + j), vl);
                vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vs, signature, vl);
                if (__riscv_vcpop_m_b32(m, vl) != 0) {
                    exists = 1;
                    break;
                }
                j += (int)vl;
            }

            if (!exists) {
                if (sig_count >= max_signatures) {
                    return sig_count;
                }
                signatures[sig_count++] = signature;
            }
        }
    }

    return sig_count;
}
