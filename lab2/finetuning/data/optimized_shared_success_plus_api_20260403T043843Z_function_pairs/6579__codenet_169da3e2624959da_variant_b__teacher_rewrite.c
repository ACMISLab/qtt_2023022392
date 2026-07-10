/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6579
 * Dataset record id: teacher::codenet_169da3e2624959da_variant_b::typed_lane_retry_v1
 * sample_id: codenet_169da3e2624959da_variant_b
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
void build_block_letter_cost_matrix(const char *s, const char *t, int n, int block_size, int cost[26][26]) {
    if (!s || !t || !cost || n <= 0 || block_size <= 0) return;

    for (int r = 0; r < 26; ++r) {
        for (int c = 0; c < 26; ++c) {
            cost[r][c] = 0;
        }
    }

    for (int base = 0; base < n; base += block_size) {
        int cnt_s[26];
        int cnt_t[26];

        for (int k = 0; k < 26; ++k) {
            cnt_s[k] = 0;
            cnt_t[k] = 0;
        }

        int end = base + block_size;
        if (end > n) end = n;

        for (int i = base; i < end; ++i) {
            unsigned char cs = (unsigned char)s[i];
            unsigned char ct = (unsigned char)t[i];

            if (cs >= 'a' && cs <= 'z') cnt_s[cs - 'a']++;
            if (ct >= 'a' && ct <= 'z') cnt_t[ct - 'a']++;
        }

        for (int r = 0; r < 26; ++r) {
            int sr = cnt_s[r];
            int *row = cost[r];
            for (int c = 0; c < 26; ++c) {
                int diff = sr - cnt_t[c];
                if (diff < 0) diff = -diff;
                row[c] += diff;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_block_letter_cost_matrix(const char *s, const char *t, int n, int block_size, int cost[26][26])
{
    if (!s || !t || !cost || n <= 0 || block_size <= 0) return;

    for (int r = 0; r < 26; ++r) {
        int *row = cost[r];
        int c = 0;
        while (c < 26) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(26 - c));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(row + c), vzero, vl);
            c += (int)vl;
        }
    }

    for (int base = 0; base < n; base += block_size) {
        int cnt_s[26];
        int cnt_t[26];

        int k = 0;
        while (k < 26) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(26 - k));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(cnt_s + k), vzero, vl);
            __riscv_vse32_v_i32m1((int32_t *)(cnt_t + k), vzero, vl);
            k += (int)vl;
        }

        int end = base + block_size;
        if (end > n) end = n;

        for (int i = base; i < end; ++i) {
            unsigned char cs = (unsigned char)s[i];
            unsigned char ct = (unsigned char)t[i];

            if (cs >= 'a' && cs <= 'z') cnt_s[cs - 'a']++;
            if (ct >= 'a' && ct <= 'z') cnt_t[ct - 'a']++;
        }

        for (int r = 0; r < 26; ++r) {
            int sr = cnt_s[r];
            int *row = cost[r];
            int c = 0;
            while (c < 26) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(26 - c));
                vint32m1_t vrow = __riscv_vle32_v_i32m1((const int32_t *)(row + c), vl);
                vint32m1_t vct = __riscv_vle32_v_i32m1((const int32_t *)(cnt_t + c), vl);
                vint32m1_t vdiff = __riscv_vsub_vx_i32m1(vct, (int32_t)sr, vl);
                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, vdiff, vl);
                vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vdiff, vneg, mneg, vl);
                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vrow, vabs, vl);
                __riscv_vse32_v_i32m1((int32_t *)(row + c), vsum, vl);
                c += (int)vl;
            }
        }
    }
}
