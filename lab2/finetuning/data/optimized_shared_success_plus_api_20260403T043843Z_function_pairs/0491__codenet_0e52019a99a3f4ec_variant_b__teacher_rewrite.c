/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0491
 * Dataset record id: teacher::codenet_0e52019a99a3f4ec_variant_b::grounded_direct_v1
 * sample_id: codenet_0e52019a99a3f4ec_variant_b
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
void accumulate_initial_window_matrix(const char words[][32], int word_count, int window, int out[26][26])
{
    int r, c, i, j;
    int base[26][26];

    if (window < 1) {
        window = 1;
    }

    for (r = 0; r < 26; r++) {
        for (c = 0; c < 26; c++) {
            base[r][c] = 0;
            out[r][c] = 0;
        }
    }

    for (i = 0; i < word_count; i++) {
        char first = words[i][0];
        int row;

        if (first >= 'a' && first <= 'z') {
            first = (char)(first - 'a' + 'A');
        }
        if (first < 'A' || first > 'Z') {
            continue;
        }
        row = first - 'A';

        for (j = 1; j <= window && (i + j) < word_count; j++) {
            char next = words[i + j][0];
            int col;

            if (next >= 'a' && next <= 'z') {
                next = (char)(next - 'a' + 'A');
            }
            if (next < 'A' || next > 'Z') {
                continue;
            }
            col = next - 'A';
            base[row][col] += (window - j + 1);
        }
    }

    for (r = 0; r < 26; r++) {
        for (c = 0; c < 26; c++) {
            int rr, cc;
            int sum = 0;
            int cnt = 0;

            for (rr = r - 1; rr <= r + 1; rr++) {
                if (rr < 0 || rr >= 26) {
                    continue;
                }
                for (cc = c - 1; cc <= c + 1; cc++) {
                    if (cc < 0 || cc >= 26) {
                        continue;
                    }
                    sum += base[rr][cc];
                    cnt++;
                }
            }

            out[r][c] = sum / (cnt > 0 ? cnt : 1);
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_initial_window_matrix(const char words[][32], int word_count, int window, int out[26][26])
{
    int r, c, i, j;
    int base[26][26];
    int idx;
    const int total_elems = 26 * 26;

    if (window < 1) {
        window = 1;
    }

    idx = 0;
    while (idx < total_elems) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total_elems - idx));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(&base[0][0] + idx), vz, vl);
        __riscv_vse32_v_i32m1((int32_t *)(&out[0][0] + idx), vz, vl);
        idx += (int)vl;
    }

    for (i = 0; i < word_count; i++) {
        char first = words[i][0];
        int row;

        if (first >= 'a' && first <= 'z') {
            first = (char)(first - 'a' + 'A');
        }
        if (first < 'A' || first > 'Z') {
            continue;
        }
        row = first - 'A';

        for (j = 1; j <= window && (i + j) < word_count; j++) {
            char next = words[i + j][0];
            int col;

            if (next >= 'a' && next <= 'z') {
                next = (char)(next - 'a' + 'A');
            }
            if (next < 'A' || next > 'Z') {
                continue;
            }
            col = next - 'A';
            base[row][col] += (window - j + 1);
        }
    }

    for (r = 0; r < 26; r++) {
        int row_start = (r > 0) ? (r - 1) : r;
        int row_end = (r < 25) ? (r + 1) : r;
        int row_cnt = row_end - row_start + 1;
        int sum_left = 0;
        int cnt_left = 0;
        int sum_right = 0;
        int cnt_right = 0;
        int rr;

        for (rr = row_start; rr <= row_end; rr++) {
            int cc;
            for (cc = 0; cc <= 1; cc++) {
                sum_left += base[rr][cc];
                cnt_left++;
            }
            for (cc = 24; cc <= 25; cc++) {
                sum_right += base[rr][cc];
                cnt_right++;
            }
        }

        out[r][0] = sum_left / (cnt_left > 0 ? cnt_left : 1);
        out[r][25] = sum_right / (cnt_right > 0 ? cnt_right : 1);

        c = 1;
        while (c <= 24) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(25 - c));
            vuint32m1_t vacc = __riscv_vmv_v_x_u32m1(0, vl);
            uint32_t denom = (uint32_t)(row_cnt * 3);

            for (rr = row_start; rr <= row_end; rr++) {
                vuint32m1_t vleft = __riscv_vle32_v_u32m1((const uint32_t *)&base[rr][c - 1], vl);
                vuint32m1_t vmid = __riscv_vle32_v_u32m1((const uint32_t *)&base[rr][c], vl);
                vuint32m1_t vright = __riscv_vle32_v_u32m1((const uint32_t *)&base[rr][c + 1], vl);
                vuint32m1_t vrow = __riscv_vadd_vv_u32m1(vleft, vmid, vl);
                vrow = __riscv_vadd_vv_u32m1(vrow, vright, vl);
                vacc = __riscv_vadd_vv_u32m1(vacc, vrow, vl);
            }

            vuint32m1_t q;
            if (denom == 9) {
                vuint32m1_t hi = __riscv_vmulhu_vx_u32m1(vacc, 0x38E38E39u, vl);
                q = __riscv_vsrl_vx_u32m1(hi, 1, vl);
            } else {
                vuint32m1_t hi3 = __riscv_vmulhu_vx_u32m1(vacc, 0xAAAAAAABu, vl);
                vuint32m1_t q3 = __riscv_vsrl_vx_u32m1(hi3, 1, vl);
                q = __riscv_vsrl_vx_u32m1(q3, 1, vl);
            }

            __riscv_vse32_v_u32m1((uint32_t *)&out[r][c], q, vl);
            c += (int)vl;
        }
    }
}
