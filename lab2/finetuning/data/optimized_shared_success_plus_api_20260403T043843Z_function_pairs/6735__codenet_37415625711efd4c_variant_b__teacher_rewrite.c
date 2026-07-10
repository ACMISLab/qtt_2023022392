/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6735
 * Dataset record id: teacher::codenet_37415625711efd4c_variant_b::grounded_direct_v1
 * sample_id: codenet_37415625711efd4c_variant_b
 * split: val
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
 * profile_bucket: vec1d_int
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
int reversed_longest_common_substring(const char *a, const char *b, int len_a, int len_b) {
    int i, j;
    int best = 0;

    if (a == 0 || b == 0 || len_a <= 0 || len_b <= 0) {
        return 0;
    }

    int rows = len_a + 1;
    int cols = len_b + 1;
    int dp[rows][cols];

    for (i = 0; i < rows; ++i) {
        dp[i][0] = 0;
    }
    for (j = 0; j < cols; ++j) {
        dp[0][j] = 0;
    }

    for (i = 1; i < rows; ++i) {
        char ca = a[len_a - i];
        for (j = 1; j < cols; ++j) {
            char cb = b[len_b - j];
            if (ca == cb) {
                dp[i][j] = dp[i - 1][j - 1] + 1;
                if (dp[i][j] > best) {
                    best = dp[i][j];
                }
            } else {
                dp[i][j] = 0;
            }
        }
    }

    return best;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reversed_longest_common_substring(const char *a, const char *b, int len_a, int len_b)
{
    if (a == 0 || b == 0 || len_a <= 0 || len_b <= 0) {
        return 0;
    }

    int best = 0;
    int cols = len_b + 1;

    int head[256];
    for (int c = 0; c < 256; ++c) {
        head[c] = 0;
    }

    int next_pos[len_b + 1];
    next_pos[0] = 0;
    for (int k = 1; k <= len_b; ++k) {
        unsigned char cb = (unsigned char)b[len_b - k];
        next_pos[k] = head[(int)cb];
        head[(int)cb] = k;
    }

    int32_t prev_row[cols];
    int32_t cur_row[cols];

    {
        int off = 0;
        while (off < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - off));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(prev_row + off), vz, vl);
            __riscv_vse32_v_i32m1((int32_t *)(cur_row + off), vz, vl);
            off += (int)vl;
        }
    }

    int32_t *prevp = prev_row;
    int32_t *curp = cur_row;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)cols);

    for (int i = 1; i <= len_a; ++i) {
        unsigned char ca = (unsigned char)a[len_a - i];

        int off0 = 0;
        while (off0 < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - off0));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(curp + off0), vz, vl);
            off0 += (int)vl;
        }

        vint32m1_t vbest = __riscv_vmv_v_x_i32m1(best, vlmax);

        int j = head[(int)ca];
        while (j != 0) {
            int j_hi = j;
            int j_lo = j;

            while (1) {
                int nxt = next_pos[j_lo];
                if (nxt != 0 && nxt == j_lo - 1) {
                    j_lo = nxt;
                    continue;
                }
                break;
            }

            int start = j_lo;
            int length = j_hi - j_lo + 1;

            int off = 0;
            while (off < length) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(length - off));
                vint32m1_t vprev = __riscv_vle32_v_i32m1((const int32_t *)(prevp + (start - 1) + off), vl);
                vint32m1_t vcur = __riscv_vadd_vx_i32m1(vprev, 1, vl);
                __riscv_vse32_v_i32m1((int32_t *)(curp + start + off), vcur, vl);
                vbest = __riscv_vmax_vv_i32m1(vbest, vcur, vl);
                off += (int)vl;
            }

            j = next_pos[j_lo];
        }

        vint32m1_t vinit = __riscv_vmv_v_x_i32m1(best, vlmax);
        vint32m1_t vred = __riscv_vredmax_vs_i32m1_i32m1(vbest, vinit, vlmax);
        int best_i = __riscv_vmv_x_s_i32m1_i32(vred);
        if (best_i > best) {
            best = best_i;
        }

        int32_t *tmp = prevp;
        prevp = curp;
        curp = tmp;
    }

    return best;
}
