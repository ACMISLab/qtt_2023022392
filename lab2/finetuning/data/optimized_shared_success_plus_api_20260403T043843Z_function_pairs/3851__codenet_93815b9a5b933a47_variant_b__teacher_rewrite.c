/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3851
 * Dataset record id: teacher::codenet_93815b9a5b933a47_variant_b::grounded_direct_v1
 * sample_id: codenet_93815b9a5b933a47_variant_b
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
int validate_and_accumulate_laplacian(const int *matrix, int rows, int cols, int stride, int *lap_sum)
{
    if (matrix == 0 || lap_sum == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return -1;
    }

    for (int r = 0; r < rows; ++r) {
        int base = r * stride;
        for (int c = 1; c < cols; ++c) {
            if (matrix[base + c] < matrix[base + c - 1]) {
                return 0;
            }
        }
    }

    for (int c = 0; c < cols; ++c) {
        for (int r = 1; r < rows; ++r) {
            if (matrix[r * stride + c] < matrix[(r - 1) * stride + c]) {
                return 0;
            }
        }
    }

    int acc = 0;
    for (int r = 1; r + 1 < rows; ++r) {
        int prev = (r - 1) * stride;
        int curr = r * stride;
        int next = (r + 1) * stride;
        for (int c = 1; c + 1 < cols; ++c) {
            acc += matrix[prev + c] + matrix[next + c] + matrix[curr + c - 1] + matrix[curr + c + 1] - 4 * matrix[curr + c];
        }
    }

    *lap_sum = acc;
    return 1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int validate_and_accumulate_laplacian(const int *matrix, int rows, int cols, int stride, int *lap_sum)
{
    if (matrix == 0 || lap_sum == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        return -1;
    }

    for (int r = 0; r < rows; ++r) {
        const int *row = matrix + (ptrdiff_t)r * (ptrdiff_t)stride;
        int c = 1;
        int remaining = cols - 1;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t v_cur = __riscv_vle32_v_i32m1((const int32_t *)(row + c), vl);
            vint32m1_t v_prev = __riscv_vle32_v_i32m1((const int32_t *)(row + c - 1), vl);
            vbool32_t m_bad = __riscv_vmslt_vv_i32m1_b32(v_cur, v_prev, vl);
            if (__riscv_vcpop_m_b32(m_bad, vl) != 0) {
                return 0;
            }
            c += (int)vl;
            remaining -= (int)vl;
        }
    }

    ptrdiff_t row_stride_bytes = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    for (int c = 0; c < cols; ++c) {
        int r = 1;
        int remaining = rows - 1;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            const int *cur_ptr = matrix + (ptrdiff_t)r * (ptrdiff_t)stride + c;
            const int *prev_ptr = matrix + (ptrdiff_t)(r - 1) * (ptrdiff_t)stride + c;
            vint32m1_t v_cur = __riscv_vlse32_v_i32m1(cur_ptr, row_stride_bytes, vl);
            vint32m1_t v_prev = __riscv_vlse32_v_i32m1(prev_ptr, row_stride_bytes, vl);
            vbool32_t m_bad = __riscv_vmslt_vv_i32m1_b32(v_cur, v_prev, vl);
            if (__riscv_vcpop_m_b32(m_bad, vl) != 0) {
                return 0;
            }

            r += (int)vl;
            remaining -= (int)vl;
        }
    }

    long long acc = 0;
    size_t vl_acc = 0;
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, 1);

    int count = cols - 2;
    if (rows >= 3 && count > 0) {
        size_t vlmax32 = __riscv_vsetvl_e32m1((size_t)count);
        vl_acc = __riscv_vsetvl_e64m2(vlmax32);
        vacc = __riscv_vmv_v_x_i64m2(0, vl_acc);

        for (int r = 1; r + 1 < rows; ++r) {
            const int *prev_row = matrix + (ptrdiff_t)(r - 1) * (ptrdiff_t)stride;
            const int *curr_row = matrix + (ptrdiff_t)r * (ptrdiff_t)stride;
            const int *next_row = matrix + (ptrdiff_t)(r + 1) * (ptrdiff_t)stride;

            int c = 1;
            int remaining = count;
            while (remaining > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

                vint32m1_t vprev = __riscv_vle32_v_i32m1((const int32_t *)(prev_row + c), vl);
                vint32m1_t vnext = __riscv_vle32_v_i32m1((const int32_t *)(next_row + c), vl);
                vint32m1_t vleft = __riscv_vle32_v_i32m1((const int32_t *)(curr_row + c - 1), vl);
                vint32m1_t vright = __riscv_vle32_v_i32m1((const int32_t *)(curr_row + c + 1), vl);
                vint32m1_t vcenter = __riscv_vle32_v_i32m1((const int32_t *)(curr_row + c), vl);

                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vprev, vnext, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vleft, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vright, vl);

                vint32m1_t vcenter4 = __riscv_vmul_vx_i32m1(vcenter, 4, vl);
                vint32m1_t v_lap = __riscv_vsub_vv_i32m1(vsum, vcenter4, vl);

                vacc = __riscv_vadd_vv_i64m2(vacc, __riscv_vsext_vf2_i64m2(v_lap, vl), vl);

                c += (int)vl;
                remaining -= (int)vl;
            }
        }
    }

    if (vl_acc != 0) {
        vint64m1_t v_init = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t v_sum = __riscv_vredsum_vs_i64m2_i64m1(vacc, v_init, vl_acc);
        acc = __riscv_vmv_x_s_i64m1_i64(v_sum);
    }

    *lap_sum = (int)acc;
    return 1;
}
