/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1324
 * Dataset record id: teacher::codenet_2f47496da0d82a39_variant_b::grounded_direct_v1
 * sample_id: codenet_2f47496da0d82a39_variant_b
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
int circular_cross_neighborhood_sum(const int *matrix, int rows, int cols, int start_row, int start_col, int step_row, int step_col, int max_visits, long long *sum_out)
{
    if (!matrix || !sum_out || rows <= 0 || cols <= 0 || max_visits <= 0) {
        return -1;
    }
    if (start_row < 0 || start_row >= rows || start_col < 0 || start_col >= cols) {
        return -1;
    }

    int r = start_row;
    int c = start_col;
    int visits = 0;
    long long total = 0;

    while (visits < max_visits) {
        int up = (r == 0) ? (rows - 1) : (r - 1);
        int down = (r + 1 == rows) ? 0 : (r + 1);
        int left = (c == 0) ? (cols - 1) : (c - 1);
        int right = (c + 1 == cols) ? 0 : (c + 1);

        total += matrix[r * cols + c];
        total += matrix[up * cols + c];
        total += matrix[down * cols + c];
        total += matrix[r * cols + left];
        total += matrix[r * cols + right];

        r += step_row;
        while (r < 0) {
            r += rows;
        }
        while (r >= rows) {
            r -= rows;
        }

        c += step_col;
        while (c < 0) {
            c += cols;
        }
        while (c >= cols) {
            c -= cols;
        }

        visits++;
        if (r == start_row && c == start_col) {
            break;
        }
    }

    *sum_out = total;
    return visits;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int circular_cross_neighborhood_sum(const int *matrix, int rows, int cols, int start_row, int start_col, int step_row, int step_col, int max_visits, long long *sum_out)
{
    if (!matrix || !sum_out || rows <= 0 || cols <= 0 || max_visits <= 0) {
        return -1;
    }
    if (start_row < 0 || start_row >= rows || start_col < 0 || start_col >= cols) {
        return -1;
    }

    int64_t step_r = (int64_t)step_row;
    int64_t step_c = (int64_t)step_col;
    int64_t step_r_abs = step_r < 0 ? -step_r : step_r;
    int64_t step_c_abs = step_c < 0 ? -step_c : step_c;

    int64_t period_r;
    if (step_row == 0) {
        period_r = 1;
    } else {
        int64_t a = (int64_t)rows;
        int64_t b = step_r_abs % a;
        while (b != 0) {
            int64_t t = a % b;
            a = b;
            b = t;
        }
        period_r = (int64_t)rows / a;
    }

    int64_t period_c;
    if (step_col == 0) {
        period_c = 1;
    } else {
        int64_t a = (int64_t)cols;
        int64_t b = step_c_abs % a;
        while (b != 0) {
            int64_t t = a % b;
            a = b;
            b = t;
        }
        period_c = (int64_t)cols / a;
    }

    int64_t pr = period_r;
    int64_t pc = period_c;
    int64_t x = pr, y = pc;
    while (y != 0) {
        int64_t t = x % y;
        x = y;
        y = t;
    }
    int64_t g = x;

    int64_t maxv = (int64_t)max_visits;
    int64_t l_div = pr / g;
    int64_t lcm_clamped;
    if (pc != 0 && l_div > (maxv / pc)) {
        lcm_clamped = maxv + 1;
    } else {
        lcm_clamped = l_div * pc;
    }

    int64_t visit64 = maxv;
    if (lcm_clamped < visit64) {
        visit64 = lcm_clamped;
    }
    int visit_limit = (int)visit64;

    const unsigned long long total_elems = (unsigned long long)rows * (unsigned long long)cols;
    if (total_elems > ((unsigned long long)(0xffffffffu / (unsigned)sizeof(int)) + 1ull)) {
        int r = start_row;
        int c = start_col;
        long long total = 0;

        for (int k = 0; k < visit_limit; ++k) {
            int up = (r == 0) ? (rows - 1) : (r - 1);
            int down = (r + 1 == rows) ? 0 : (r + 1);
            int left = (c == 0) ? (cols - 1) : (c - 1);
            int right = (c + 1 == cols) ? 0 : (c + 1);

            total += matrix[(int64_t)r * (int64_t)cols + c];
            total += matrix[(int64_t)up * (int64_t)cols + c];
            total += matrix[(int64_t)down * (int64_t)cols + c];
            total += matrix[(int64_t)r * (int64_t)cols + left];
            total += matrix[(int64_t)r * (int64_t)cols + right];

            int64_t r_next = (int64_t)r + (int64_t)step_row;
            r_next %= (int64_t)rows;
            if (r_next < 0) r_next += rows;
            r = (int)r_next;

            int64_t c_next = (int64_t)c + (int64_t)step_col;
            c_next %= (int64_t)cols;
            if (c_next < 0) c_next += cols;
            c = (int)c_next;
        }

        *sum_out = total;
        return visit_limit;
    }

    const int step_r_mod = (rows != 0) ? (step_row % rows) : 0;
    const int step_c_mod = (cols != 0) ? (step_col % cols) : 0;

    int r0 = start_row;
    int c0 = start_col;

    int64_t tail_total = 0;
    int vec_end = 0;

    const size_t vl = __riscv_vsetvl_e32m1((size_t)visit_limit);
    vint64m2_t acc = __riscv_vmv_v_x_i64m2(0, vl);

    if (vl >= 2) {
        vec_end = (visit_limit / (int)vl) * (int)vl;
        const vuint32m1_t vid_u = __riscv_vid_v_u32m1(vl);
        const vint32m1_t vid = __riscv_vreinterpret_v_u32m1_i32m1(vid_u);

        for (int k0 = 0; k0 < vec_end; k0 += (int)vl) {
            vint32m1_t r_tmp = __riscv_vadd_vx_i32m1(__riscv_vmul_vx_i32m1(vid, step_r_mod, vl), r0, vl);
            vint32m1_t c_tmp = __riscv_vadd_vx_i32m1(__riscv_vmul_vx_i32m1(vid, step_c_mod, vl), c0, vl);

            vint32m1_t rr = __riscv_vrem_vx_i32m1(r_tmp, rows, vl);
            vint32m1_t cc = __riscv_vrem_vx_i32m1(c_tmp, cols, vl);

            vbool32_t rr_neg = __riscv_vmslt_vx_i32m1_b32(rr, 0, vl);
            vbool32_t cc_neg = __riscv_vmslt_vx_i32m1_b32(cc, 0, vl);
            rr = __riscv_vmerge_vvm_i32m1(rr, __riscv_vadd_vx_i32m1(rr, rows, vl), rr_neg, vl);
            cc = __riscv_vmerge_vvm_i32m1(cc, __riscv_vadd_vx_i32m1(cc, cols, vl), cc_neg, vl);

            vint32m1_t up = __riscv_vsub_vx_i32m1(rr, 1, vl);
            vint32m1_t down = __riscv_vadd_vx_i32m1(rr, 1, vl);
            vint32m1_t left = __riscv_vsub_vx_i32m1(cc, 1, vl);
            vint32m1_t right = __riscv_vadd_vx_i32m1(cc, 1, vl);

            up = __riscv_vmerge_vxm_i32m1(up, rows - 1, __riscv_vmseq_vx_i32m1_b32(rr, 0, vl), vl);
            down = __riscv_vmerge_vxm_i32m1(down, 0, __riscv_vmseq_vx_i32m1_b32(down, rows, vl), vl);
            left = __riscv_vmerge_vxm_i32m1(left, cols - 1, __riscv_vmseq_vx_i32m1_b32(cc, 0, vl), vl);
            right = __riscv_vmerge_vxm_i32m1(right, 0, __riscv_vmseq_vx_i32m1_b32(right, cols, vl), vl);

            vint32m1_t rr_cols = __riscv_vmul_vx_i32m1(rr, cols, vl);
            vint32m1_t up_cols = __riscv_vmul_vx_i32m1(up, cols, vl);
            vint32m1_t down_cols = __riscv_vmul_vx_i32m1(down, cols, vl);

            vuint32m1_t idx_center = __riscv_vreinterpret_v_i32m1_u32m1(__riscv_vadd_vv_i32m1(rr_cols, cc, vl));
            vuint32m1_t idx_up = __riscv_vreinterpret_v_i32m1_u32m1(__riscv_vadd_vv_i32m1(up_cols, cc, vl));
            vuint32m1_t idx_down = __riscv_vreinterpret_v_i32m1_u32m1(__riscv_vadd_vv_i32m1(down_cols, cc, vl));
            vuint32m1_t idx_left = __riscv_vreinterpret_v_i32m1_u32m1(__riscv_vadd_vv_i32m1(rr_cols, left, vl));
            vuint32m1_t idx_right = __riscv_vreinterpret_v_i32m1_u32m1(__riscv_vadd_vv_i32m1(rr_cols, right, vl));

            vuint32m1_t off_center = __riscv_vmul_vx_u32m1(idx_center, (uint32_t)sizeof(int), vl);
            vuint32m1_t off_up = __riscv_vmul_vx_u32m1(idx_up, (uint32_t)sizeof(int), vl);
            vuint32m1_t off_down = __riscv_vmul_vx_u32m1(idx_down, (uint32_t)sizeof(int), vl);
            vuint32m1_t off_left = __riscv_vmul_vx_u32m1(idx_left, (uint32_t)sizeof(int), vl);
            vuint32m1_t off_right = __riscv_vmul_vx_u32m1(idx_right, (uint32_t)sizeof(int), vl);

            const int32_t *base = (const int32_t *)matrix;
            vint32m1_t v_center = __riscv_vloxei32_v_i32m1(base, off_center, vl);
            vint32m1_t v_up = __riscv_vloxei32_v_i32m1(base, off_up, vl);
            vint32m1_t v_down = __riscv_vloxei32_v_i32m1(base, off_down, vl);
            vint32m1_t v_left = __riscv_vloxei32_v_i32m1(base, off_left, vl);
            vint32m1_t v_right = __riscv_vloxei32_v_i32m1(base, off_right, vl);

            vint64m2_t sum64 = __riscv_vwadd_vv_i64m2(v_center, v_up, vl);
            sum64 = __riscv_vadd_vv_i64m2(sum64, __riscv_vwadd_vx_i64m2(v_down, 0, vl), vl);
            sum64 = __riscv_vadd_vv_i64m2(sum64, __riscv_vwadd_vx_i64m2(v_left, 0, vl), vl);
            sum64 = __riscv_vadd_vv_i64m2(sum64, __riscv_vwadd_vx_i64m2(v_right, 0, vl), vl);

            acc = __riscv_vadd_vv_i64m2(acc, sum64, vl);

            int64_t r_next = (int64_t)r0 + (int64_t)step_r_mod * (int64_t)vl;
            r_next %= (int64_t)rows;
            if (r_next < 0) r_next += rows;
            r0 = (int)r_next;

            int64_t c_next = (int64_t)c0 + (int64_t)step_c_mod * (int64_t)vl;
            c_next %= (int64_t)cols;
            if (c_next < 0) c_next += cols;
            c0 = (int)c_next;
        }
    }

    int64_t vec_total = 0;
    if (vec_end != 0) {
        vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(acc, __riscv_vmv_v_x_i64m1(0, vl), vl);
        __riscv_vse64_v_i64m1(&vec_total, red, (size_t)1);
    }

    for (int k = vec_end; k < visit_limit; ++k) {
        int up = (r0 == 0) ? (rows - 1) : (r0 - 1);
        int down = (r0 + 1 == rows) ? 0 : (r0 + 1);
        int left = (c0 == 0) ? (cols - 1) : (c0 - 1);
        int right = (c0 + 1 == cols) ? 0 : (c0 + 1);

        const int *row_r = matrix + (int64_t)r0 * (int64_t)cols;
        const int *row_up = matrix + (int64_t)up * (int64_t)cols;
        const int *row_down = matrix + (int64_t)down * (int64_t)cols;

        tail_total += (int64_t)row_r[c0];
        tail_total += (int64_t)row_up[c0];
        tail_total += (int64_t)row_down[c0];
        tail_total += (int64_t)row_r[left];
        tail_total += (int64_t)row_r[right];

        int64_t r_next = (int64_t)r0 + (int64_t)step_r_mod;
        r_next %= (int64_t)rows;
        if (r_next < 0) r_next += rows;
        r0 = (int)r_next;

        int64_t c_next = (int64_t)c0 + (int64_t)step_c_mod;
        c_next %= (int64_t)cols;
        if (c_next < 0) c_next += cols;
        c0 = (int)c_next;
    }

    *sum_out = (long long)(vec_total + tail_total);
    return visit_limit;
}
