/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3689
 * Dataset record id: teacher::codenet_8d44ddd3c1ff2f8d_variant_a::grounded_direct_v1
 * sample_id: codenet_8d44ddd3c1ff2f8d_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int register_unique_stride_row(const int *source, int n, int stride, int clamp_floor,
                               int *rows_flat, int *row_score, int row_count, int max_rows) {
    if (!source || !rows_flat || !row_score || n <= 0 || stride <= 0 || row_count < 0 || max_rows < 0) {
        return row_count;
    }

    int score = 0;
    for (int c = 0; c < n; ++c) {
        int v = source[c];
        if ((c % stride) == 0 && v < clamp_floor) {
            v = clamp_floor;
        }
        if (v >= 0) {
            score += v;
        } else {
            score -= v;
        }
    }

    for (int r = 0; r < row_count; ++r) {
        int mismatch = 0;
        int base = r * n;
        for (int c = 0; c < n; ++c) {
            int v = source[c];
            if ((c % stride) == 0 && v < clamp_floor) {
                v = clamp_floor;
            }
            if (rows_flat[base + c] != v) {
                mismatch = 1;
                break;
            }
        }
        if (!mismatch) {
            if (score > row_score[r]) {
                row_score[r] = score;
            }
            return row_count;
        }
    }

    if (row_count >= max_rows) {
        return row_count;
    }

    int write_base = row_count * n;
    for (int c = 0; c < n; ++c) {
        int v = source[c];
        if ((c % stride) == 0 && v < clamp_floor) {
            v = clamp_floor;
        }
        rows_flat[write_base + c] = v;
    }
    row_score[row_count] = score;
    return row_count + 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int register_unique_stride_row(const int *source, int n, int stride, int clamp_floor,
                               int *rows_flat, int *row_score, int row_count, int max_rows)
{
    if (!source || !rows_flat || !row_score || n <= 0 || stride <= 0 || row_count < 0 || max_rows < 0) {
        return row_count;
    }

    int normalized[n];

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vs = __riscv_vle32_v_i32m1((const int32_t *)(source + i), vl);
        __riscv_vse32_v_i32m1((int32_t *)(normalized + i), vs, vl);
        i += (int)vl;
    }

    {
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        int count = (n + stride - 1) / stride;
        for (int i = 0; i < count; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(count - i));
            int *base = normalized + (size_t)i * (size_t)stride;
            vint32m1_t v = __riscv_vlse32_v_i32m1((const int32_t *)base, byte_stride, vl);
            v = __riscv_vmax_vx_i32m1(v, (int32_t)clamp_floor, vl);
            __riscv_vsse32_v_i32m1((int32_t *)base, byte_stride, v, vl);
            i += (int)vl;
        }
    }

    int score_tail = 0;
    int i = 0;
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vacc = vzero;
    for (; i + (int)vlmax <= n; i += (int)vlmax) {
        const size_t vl = vlmax;
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(normalized + i), vl);
        vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, v, vl);
        vint32m1_t vabs = __riscv_vmax_vv_i32m1(v, vneg, vl);
        vacc = __riscv_vadd_vv_i32m1(vacc, vabs, vl);
    }
    for (; i < n; ++i) {
        int v = normalized[i];
        if (v >= 0) {
            score_tail += v;
        } else {
            score_tail -= v;
        }
    }

    int32_t score_vec = 0;
    {
        vint32m1_t v_red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        __riscv_vse32_v_i32m1(&score_vec, v_red, 1);
    }

    int score = (int)score_vec + score_tail;

    for (int r = 0; r < row_count; ++r) {
        int mismatch = 0;
        int base = r * n;
        for (int c = 0; c < n; ++c) {
            if (rows_flat[base + c] != normalized[c]) {
                mismatch = 1;
                break;
            }
        }
        if (!mismatch) {
            if (score > row_score[r]) {
                row_score[r] = score;
            }
            return row_count;
        }
    }

    if (row_count >= max_rows) {
        return row_count;
    }

    {
        int write_base = row_count * n;
        for (int j = 0; j < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(normalized + j), vl);
            __riscv_vse32_v_i32m1((int32_t *)(rows_flat + write_base + j), v, vl);
            j += (int)vl;
        }
    }

    row_score[row_count] = score;
    return row_count + 1;
}
