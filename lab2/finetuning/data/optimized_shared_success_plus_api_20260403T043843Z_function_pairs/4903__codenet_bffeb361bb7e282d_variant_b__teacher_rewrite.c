/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4903
 * Dataset record id: teacher::codenet_bffeb361bb7e282d_variant_b::grounded_direct_v1
 * sample_id: codenet_bffeb361bb7e282d_variant_b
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
void neighborhood_duplicate_energy(const int *grid, int rows, int cols, int *out) {
    int r, c, dr, dc;

    if (rows <= 0 || cols <= 0) {
        return;
    }

    for (r = 0; r < rows; ++r) {
        for (c = 0; c < cols; ++c) {
            if (r == 0 || c == 0 || r == rows - 1 || c == cols - 1) {
                out[r * cols + c] = 0;
                continue;
            }

            int window[9];
            int k = 0;
            for (dr = -1; dr <= 1; ++dr) {
                for (dc = -1; dc <= 1; ++dc) {
                    window[k++] = grid[(r + dr) * cols + (c + dc)];
                }
            }

            for (int i = 1; i < 9; ++i) {
                int key = window[i];
                int j = i - 1;
                while (j >= 0 && window[j] > key) {
                    window[j + 1] = window[j];
                    --j;
                }
                window[j + 1] = key;
            }

            int score = 0;
            int i = 0;
            while (i < 8) {
                if (window[i] == window[i + 1]) {
                    score += window[i];
                    i += 2;
                } else {
                    i += 1;
                }
            }

            out[r * cols + c] = score;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_duplicate_energy(const int *grid, int rows, int cols, int *out)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    const int32_t *g = (const int32_t *)grid;
    int32_t *o = (int32_t *)out;

    if (rows == 1 || cols == 1) {
        const size_t total = (size_t)rows * (size_t)cols;
        size_t idx = 0;
        while (idx < total) {
            size_t vl = __riscv_vsetvl_e32m1(total - idx);
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(o + idx, vz, vl);
            idx += vl;
        }
        return;
    }

    {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(o + c, vz, vl);
            __riscv_vse32_v_i32m1(o + (rows - 1) * cols + c, vz, vl);
            c += (int)vl;
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        o[r * cols] = 0;
        o[r * cols + (cols - 1)] = 0;

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            const int32_t *row_m1 = g + (r - 1) * cols + (c - 1);
            const int32_t *row_0 = g + r * cols + (c - 1);
            const int32_t *row_p1 = g + (r + 1) * cols + (c - 1);

            vint32m1_t x0 = __riscv_vle32_v_i32m1(row_m1, vl);
            vint32m1_t x1 = __riscv_vle32_v_i32m1(row_m1 + 1, vl);
            vint32m1_t x2 = __riscv_vle32_v_i32m1(row_m1 + 2, vl);
            vint32m1_t x3 = __riscv_vle32_v_i32m1(row_0, vl);
            vint32m1_t x4 = __riscv_vle32_v_i32m1(row_0 + 1, vl);
            vint32m1_t x5 = __riscv_vle32_v_i32m1(row_0 + 2, vl);
            vint32m1_t x6 = __riscv_vle32_v_i32m1(row_p1, vl);
            vint32m1_t x7 = __riscv_vle32_v_i32m1(row_p1 + 1, vl);
            vint32m1_t x8 = __riscv_vle32_v_i32m1(row_p1 + 2, vl);

#define SWAP_MINMAX(a, b)                                \
    do {                                                 \
        vint32m1_t vmin = __riscv_vmin_vv_i32m1(a, b, vl); \
        vint32m1_t vmax = __riscv_vmax_vv_i32m1(a, b, vl); \
        (a) = vmin;                                      \
        (b) = vmax;                                      \
    } while (0)

            for (int phase = 0; phase < 9; phase++) {
                if ((phase & 1) == 0) {
                    SWAP_MINMAX(x0, x1);
                    SWAP_MINMAX(x2, x3);
                    SWAP_MINMAX(x4, x5);
                    SWAP_MINMAX(x6, x7);
                } else {
                    SWAP_MINMAX(x1, x2);
                    SWAP_MINMAX(x3, x4);
                    SWAP_MINMAX(x5, x6);
                    SWAP_MINMAX(x7, x8);
                }
            }

#undef SWAP_MINMAX

            vbool32_t sel0 = __riscv_vmseq_vv_i32m1_b32(x0, x1, vl);
            vbool32_t sel1 = __riscv_vmand_mm_b32(__riscv_vmseq_vv_i32m1_b32(x1, x2, vl),
                                                  __riscv_vmnot_m_b32(sel0, vl), vl);
            vbool32_t sel2 = __riscv_vmand_mm_b32(__riscv_vmseq_vv_i32m1_b32(x2, x3, vl),
                                                  __riscv_vmnot_m_b32(sel1, vl), vl);
            vbool32_t sel3 = __riscv_vmand_mm_b32(__riscv_vmseq_vv_i32m1_b32(x3, x4, vl),
                                                  __riscv_vmnot_m_b32(sel2, vl), vl);
            vbool32_t sel4 = __riscv_vmand_mm_b32(__riscv_vmseq_vv_i32m1_b32(x4, x5, vl),
                                                  __riscv_vmnot_m_b32(sel3, vl), vl);
            vbool32_t sel5 = __riscv_vmand_mm_b32(__riscv_vmseq_vv_i32m1_b32(x5, x6, vl),
                                                  __riscv_vmnot_m_b32(sel4, vl), vl);
            vbool32_t sel6 = __riscv_vmand_mm_b32(__riscv_vmseq_vv_i32m1_b32(x6, x7, vl),
                                                  __riscv_vmnot_m_b32(sel5, vl), vl);
            vbool32_t sel7 = __riscv_vmand_mm_b32(__riscv_vmseq_vv_i32m1_b32(x7, x8, vl),
                                                  __riscv_vmnot_m_b32(sel6, vl), vl);

            vint32m1_t score = __riscv_vmv_v_x_i32m1(0, vl);
            score = __riscv_vadd_vv_i32m1_m(sel0, score, x0, vl);
            score = __riscv_vadd_vv_i32m1_m(sel1, score, x1, vl);
            score = __riscv_vadd_vv_i32m1_m(sel2, score, x2, vl);
            score = __riscv_vadd_vv_i32m1_m(sel3, score, x3, vl);
            score = __riscv_vadd_vv_i32m1_m(sel4, score, x4, vl);
            score = __riscv_vadd_vv_i32m1_m(sel5, score, x5, vl);
            score = __riscv_vadd_vv_i32m1_m(sel6, score, x6, vl);
            score = __riscv_vadd_vv_i32m1_m(sel7, score, x7, vl);

            __riscv_vse32_v_i32m1(o + r * cols + c, score, vl);
            c += (int)vl;
        }
    }
}
