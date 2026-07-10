/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1785
 * Dataset record id: teacher::codenet_400b0a6f52b0acb3_variant_b::grounded_direct_v1
 * sample_id: codenet_400b0a6f52b0acb3_variant_b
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
void accumulate_ragged_neighborhood(const int valid_cols[12], const int in[12][31], int out[12][31]) {
    for (int i = 0; i < 12; ++i) {
        int len_i = valid_cols[i];
        if (len_i < 0) len_i = 0;
        if (len_i > 31) len_i = 31;

        for (int jb = 0; jb < len_i; jb += 4) {
            int j_end = jb + 4;
            if (j_end > len_i) j_end = len_i;

            for (int j = jb; j < j_end; ++j) {
                int sum = 0;
                int cnt = 0;

                for (int r = i - 1; r <= i + 1; ++r) {
                    if (r < 0 || r >= 12) continue;

                    int len_r = valid_cols[r];
                    if (len_r < 0) len_r = 0;
                    if (len_r > 31) len_r = 31;

                    int c0 = j - 1;
                    int c1 = j + 1;
                    if (c0 < 0) c0 = 0;
                    if (c1 >= len_r) c1 = len_r - 1;

                    for (int c = c0; c <= c1; ++c) {
                        sum += in[r][c];
                        cnt++;
                    }
                }

                out[i][j] = (cnt > 0) ? (sum + cnt / 2) / cnt : 0;
            }
        }

        for (int j = len_i; j < 31; ++j) {
            out[i][j] = 0;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_ragged_neighborhood(const int valid_cols[12], const int in[12][31], int out[12][31]) {
    for (int i = 0; i < 12; ++i) {
        int len_i = valid_cols[i];
        if (len_i < 0) len_i = 0;
        if (len_i > 31) len_i = 31;

        int rows[3];
        int row_lens[3];
        int row_count = 0;
        int min_len = 31;

        for (int r = i - 1; r <= i + 1; ++r) {
            if (r < 0 || r >= 12) continue;
            int len_r = valid_cols[r];
            if (len_r < 0) len_r = 0;
            if (len_r > 31) len_r = 31;
            rows[row_count] = r;
            row_lens[row_count] = len_r;
            if (len_r < min_len) min_len = len_r;
            row_count++;
        }

        int interior_hi = len_i - 1;
        int t = min_len - 2;
        if (interior_hi > t) interior_hi = t;

        if (interior_hi >= 1) {
            int cnt = row_count * 3;
            int add = cnt / 2;
            int j = 1;
            while (j <= interior_hi) {
                int remaining = interior_hi - j + 1;
                unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)remaining);

                vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

                for (int k = 0; k < row_count; ++k) {
                    int r = rows[k];
                    vint32m1_t v0 = __riscv_vle32_v_i32m1((const int32_t *)&in[r][j - 1], vl);
                    vint32m1_t v1 = __riscv_vle32_v_i32m1((const int32_t *)&in[r][j], vl);
                    vint32m1_t v2 = __riscv_vle32_v_i32m1((const int32_t *)&in[r][j + 1], vl);
                    vint32m1_t vt = __riscv_vadd_vv_i32m1(v0, v1, vl);
                    vt = __riscv_vadd_vv_i32m1(vt, v2, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vt, vl);
                }

                vint32m1_t vround = __riscv_vadd_vx_i32m1(vsum, add, vl);
                vint32m1_t vout = __riscv_vdiv_vx_i32m1(vround, cnt, vl);
                __riscv_vse32_v_i32m1((int32_t *)&out[i][j], vout, vl);
                j += (int)vl;
            }
        }

        for (int j = 0; j < len_i; ++j) {
            if (j >= 1 && j <= interior_hi) continue;

            int sum = 0;
            int cnt = 0;

            for (int k = 0; k < row_count; ++k) {
                int r = rows[k];
                int len_r = row_lens[k];

                int c0 = j - 1;
                int c1 = j + 1;
                if (c0 < 0) c0 = 0;
                if (c1 >= len_r) c1 = len_r - 1;

                for (int c = c0; c <= c1; ++c) {
                    sum += in[r][c];
                    cnt++;
                }
            }

            out[i][j] = (cnt > 0) ? (sum + cnt / 2) / cnt : 0;
        }

        int j = len_i;
        while (j < 31) {
            int remaining = 31 - j;
            unsigned long vl = __riscv_vsetvl_e32m1((unsigned long)remaining);
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)&out[i][j], vz, vl);
            j += (int)vl;
        }
    }
}
