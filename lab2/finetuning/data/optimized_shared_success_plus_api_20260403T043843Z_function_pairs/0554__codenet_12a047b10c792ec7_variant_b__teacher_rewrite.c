/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0554
 * Dataset record id: teacher::codenet_12a047b10c792ec7_variant_b::grounded_direct_v1
 * sample_id: codenet_12a047b10c792ec7_variant_b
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
int count_neighborhood_sum_matches(const int *matrix, int rows, int cols, int radius, int target_sum) {
    if (matrix == 0 || rows <= 0 || cols <= 0 || radius < 0) {
        return 0;
    }

    int cnt = 0;

    for (int r = 0; r < rows; ++r) {
        int r_begin = r - radius;
        int r_end = r + radius;
        if (r_begin < 0) r_begin = 0;
        if (r_end >= rows) r_end = rows - 1;

        for (int c = 0; c < cols; ++c) {
            int c_begin = c - radius;
            int c_end = c + radius;
            if (c_begin < 0) c_begin = 0;
            if (c_end >= cols) c_end = cols - 1;

            int sum = 0;
            for (int rr = r_begin; rr <= r_end; ++rr) {
                const int *row_ptr = matrix + rr * cols;
                for (int cc = c_begin; cc <= c_end; ++cc) {
                    sum += row_ptr[cc];
                }
            }

            if (sum == target_sum) {
                ++cnt;
            }
        }
    }

    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_neighborhood_sum_matches(const int *matrix, int rows, int cols, int radius, int target_sum)
{
    if (matrix == 0 || rows <= 0 || cols <= 0 || radius < 0) {
        return 0;
    }

    extern void *calloc(size_t, size_t);
    extern void free(void *);

    const size_t ps_stride = (size_t)cols + 1u;
    const size_t ps_rows = (size_t)rows + 1u;
    const size_t ps_elems = ps_stride * ps_rows;
    int *ps = (int *)calloc(ps_elems, sizeof(int));
    if (!ps) {
        int cnt = 0;
        for (int r = 0; r < rows; ++r) {
            int r_begin = r - radius;
            int r_end = r + radius;
            if (r_begin < 0) r_begin = 0;
            if (r_end >= rows) r_end = rows - 1;

            for (int c = 0; c < cols; ++c) {
                int c_begin = c - radius;
                int c_end = c + radius;
                if (c_begin < 0) c_begin = 0;
                if (c_end >= cols) c_end = cols - 1;

                int sum = 0;
                for (int rr = r_begin; rr <= r_end; ++rr) {
                    const int *row_ptr = matrix + (size_t)rr * (size_t)cols;
                    for (int cc = c_begin; cc <= c_end; ++cc) {
                        sum += row_ptr[cc];
                    }
                }

                if (sum == target_sum) {
                    ++cnt;
                }
            }
        }
        return cnt;
    }

    for (int r = 0; r < rows; ++r) {
        const int *row_ptr = matrix + (size_t)r * (size_t)cols;
        int *ps_prev = ps + (size_t)r * ps_stride;
        int *ps_cur = ps + (size_t)(r + 1) * ps_stride;
        int row_acc = 0;
        for (int c = 0; c < cols; ++c) {
            row_acc += row_ptr[c];
            ps_cur[c + 1] = ps_prev[c + 1] + row_acc;
        }
    }

    int rad_r = radius;
    if (rad_r > rows - 1) rad_r = rows - 1;
    int rad_c = radius;
    if (rad_c > cols - 1) rad_c = cols - 1;

    const int cols_minus_rad = cols - rad_c;
    const int segA_end = (rad_c < cols_minus_rad) ? rad_c : cols_minus_rad;
    const int segMid_end = (rad_c > cols_minus_rad) ? rad_c : cols_minus_rad;

    int cnt = 0;
    for (int r = 0; r < rows; ++r) {
        int r0 = r - rad_r;
        int r1 = r + rad_r;
        if (r0 < 0) r0 = 0;
        if (r1 >= rows) r1 = rows - 1;

        const int *ps_top = ps + (size_t)r0 * ps_stride;
        const int *ps_bot = ps + (size_t)(r1 + 1) * ps_stride;

        const int const_right = ps_bot[cols] - ps_top[cols];

        for (int c = 0; c < segA_end; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(segA_end - c));
            const int off = c + rad_c + 1;
            vint32m1_t vbot = __riscv_vle32_v_i32m1(ps_bot + off, vl);
            vint32m1_t vtop = __riscv_vle32_v_i32m1(ps_top + off, vl);
            vint32m1_t vsum = __riscv_vsub_vv_i32m1(vbot, vtop, vl);
            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vsum, target_sum, vl);
            cnt += (int)__riscv_vcpop_m_b32(meq, vl);
            c += (int)vl;
        }

        if (rad_c <= cols_minus_rad) {
            for (int c = rad_c, end = cols_minus_rad; c < end; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(end - c));
                const int off1 = c + rad_c + 1;
                const int off0 = c - rad_c;
                vint32m1_t vbot1 = __riscv_vle32_v_i32m1(ps_bot + off1, vl);
                vint32m1_t vtop1 = __riscv_vle32_v_i32m1(ps_top + off1, vl);
                vint32m1_t vbot0 = __riscv_vle32_v_i32m1(ps_bot + off0, vl);
                vint32m1_t vtop0 = __riscv_vle32_v_i32m1(ps_top + off0, vl);
                vint32m1_t vdiff1 = __riscv_vsub_vv_i32m1(vbot1, vtop1, vl);
                vint32m1_t vdiff0 = __riscv_vsub_vv_i32m1(vbot0, vtop0, vl);
                vint32m1_t vsum = __riscv_vsub_vv_i32m1(vdiff1, vdiff0, vl);
                vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vsum, target_sum, vl);
                cnt += (int)__riscv_vcpop_m_b32(meq, vl);
                c += (int)vl;
            }
        } else {
            const int start = cols_minus_rad;
            const int end = rad_c;
            if (const_right == target_sum) {
                cnt += (end - start);
            }
        }

        for (int c = segMid_end; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            const int off0 = c - rad_c;
            vint32m1_t vbot0 = __riscv_vle32_v_i32m1(ps_bot + off0, vl);
            vint32m1_t vtop0 = __riscv_vle32_v_i32m1(ps_top + off0, vl);
            vint32m1_t vdiff0 = __riscv_vsub_vv_i32m1(vbot0, vtop0, vl);
            vint32m1_t vsum = __riscv_vadd_vx_i32m1(__riscv_vneg_v_i32m1(vdiff0, vl), const_right, vl);
            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vsum, target_sum, vl);
            cnt += (int)__riscv_vcpop_m_b32(meq, vl);
            c += (int)vl;
        }
    }

    free(ps);
    return cnt;
}
