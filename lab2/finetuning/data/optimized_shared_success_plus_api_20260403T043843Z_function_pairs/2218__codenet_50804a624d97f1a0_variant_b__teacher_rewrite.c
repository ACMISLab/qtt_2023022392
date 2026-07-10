/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2218
 * Dataset record id: teacher::codenet_50804a624d97f1a0_variant_b::grounded_direct_v1
 * sample_id: codenet_50804a624d97f1a0_variant_b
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
long accumulate_grid_neighborhood(
    const int *matrix,
    int rows,
    int cols,
    int r_begin,
    int r_end,
    int c_begin,
    int c_end,
    int delta)
{
    long result = 0;
    if (matrix == 0 || rows < 3 || cols < 3 || delta <= 0) {
        return 0;
    }

    if (r_begin < 1) {
        r_begin = 1;
    }
    if (c_begin < 1) {
        c_begin = 1;
    }
    if (r_end > rows - 1) {
        r_end = rows - 1;
    }
    if (c_end > cols - 1) {
        c_end = cols - 1;
    }

    for (int r = r_begin; r < r_end; r += delta) {
        const int *top = matrix + (long)(r - 1) * cols;
        const int *mid = matrix + (long)r * cols;
        const int *bot = matrix + (long)(r + 1) * cols;

        for (int c = c_begin; c < c_end; c += delta) {
            long neighborhood_sum =
                (long)top[c - 1] + top[c] + top[c + 1] +
                mid[c - 1] + mid[c] + mid[c + 1] +
                bot[c - 1] + bot[c] + bot[c + 1];

            result += neighborhood_sum * delta;
        }
    }

    return result;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long accumulate_grid_neighborhood(const int *matrix, int rows, int cols, int r_begin, int r_end, int c_begin, int c_end, int delta)
{
    if (matrix == 0 || rows < 3 || cols < 3 || delta <= 0) {
        return 0;
    }

    if (r_begin < 1) {
        r_begin = 1;
    }
    if (c_begin < 1) {
        c_begin = 1;
    }
    if (r_end > rows - 1) {
        r_end = rows - 1;
    }
    if (c_end > cols - 1) {
        c_end = cols - 1;
    }

    if (r_begin >= r_end || c_begin >= c_end) {
        return 0;
    }

    int span_c = c_end - c_begin;
    int count_c = (span_c + delta - 1) / delta;
    if (count_c <= 0) {
        return 0;
    }

    ptrdiff_t stride_bytes = (ptrdiff_t)delta * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int r = r_begin; r < r_end; r += delta) {
        const int *top = matrix + (long)(r - 1) * cols;
        const int *mid = matrix + (long)r * cols;
        const int *bot = matrix + (long)(r + 1) * cols;

        for (int done = 0; done < count_c; done += (int)vlmax) {
            size_t remaining = (size_t)(count_c - done);
            vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vlmax);
            int c0 = c_begin + done * delta;

            vint32m1_t t0 = __riscv_vlse32_v_i32m1_m(m, top + c0 - 1, stride_bytes, vlmax);
            vint32m1_t t1 = __riscv_vlse32_v_i32m1_m(m, top + c0, stride_bytes, vlmax);
            vint32m1_t t2 = __riscv_vlse32_v_i32m1_m(m, top + c0 + 1, stride_bytes, vlmax);

            vint32m1_t m0 = __riscv_vlse32_v_i32m1_m(m, mid + c0 - 1, stride_bytes, vlmax);
            vint32m1_t m1 = __riscv_vlse32_v_i32m1_m(m, mid + c0, stride_bytes, vlmax);
            vint32m1_t m2 = __riscv_vlse32_v_i32m1_m(m, mid + c0 + 1, stride_bytes, vlmax);

            vint32m1_t b0 = __riscv_vlse32_v_i32m1_m(m, bot + c0 - 1, stride_bytes, vlmax);
            vint32m1_t b1 = __riscv_vlse32_v_i32m1_m(m, bot + c0, stride_bytes, vlmax);
            vint32m1_t b2 = __riscv_vlse32_v_i32m1_m(m, bot + c0 + 1, stride_bytes, vlmax);

            vacc = __riscv_vadd_vv_i64m2_m(m, vacc, __riscv_vwmul_vx_i64m2(t0, delta, vlmax), vlmax);
            vacc = __riscv_vadd_vv_i64m2_m(m, vacc, __riscv_vwmul_vx_i64m2(t1, delta, vlmax), vlmax);
            vacc = __riscv_vadd_vv_i64m2_m(m, vacc, __riscv_vwmul_vx_i64m2(t2, delta, vlmax), vlmax);
            vacc = __riscv_vadd_vv_i64m2_m(m, vacc, __riscv_vwmul_vx_i64m2(m0, delta, vlmax), vlmax);
            vacc = __riscv_vadd_vv_i64m2_m(m, vacc, __riscv_vwmul_vx_i64m2(m1, delta, vlmax), vlmax);
            vacc = __riscv_vadd_vv_i64m2_m(m, vacc, __riscv_vwmul_vx_i64m2(m2, delta, vlmax), vlmax);
            vacc = __riscv_vadd_vv_i64m2_m(m, vacc, __riscv_vwmul_vx_i64m2(b0, delta, vlmax), vlmax);
            vacc = __riscv_vadd_vv_i64m2_m(m, vacc, __riscv_vwmul_vx_i64m2(b1, delta, vlmax), vlmax);
            vacc = __riscv_vadd_vv_i64m2_m(m, vacc, __riscv_vwmul_vx_i64m2(b2, delta, vlmax), vlmax);
        }
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
    return (long)__riscv_vmv_x_s_i64m1_i64(vsum);
}
