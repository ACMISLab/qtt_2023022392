/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4763
 * Dataset record id: teacher::codenet_b943dcec17cf5d9d_variant_b::grounded_direct_v1
 * sample_id: codenet_b943dcec17cf5d9d_variant_b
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
void matrix_digit_neighborhood_sum(const int *src, int rows, int cols, int *dst) {
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int sum = 0;
            int nr = r - 1;
            while (nr <= r + 1) {
                int nc = c - 1;
                while (nc <= c + 1) {
                    if (nr >= 0 && nr < rows && nc >= 0 && nc < cols) {
                        int v = src[nr * cols + nc];
                        unsigned int u = (unsigned int)(v < 0 ? -(long long)v : v);
                        int digits = 1;
                        while (u >= 10U) {
                            u /= 10U;
                            digits++;
                        }
                        sum += digits;
                    }
                    nc++;
                }
                nr++;
            }
            dst[r * cols + c] = sum;
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void matrix_digit_neighborhood_sum(const int *src, int rows, int cols, int *dst) {
    if (!src || !dst || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        int r_min = (r > 0) ? (r - 1) : r;
        int r_max = (r + 1 < rows) ? (r + 1) : r;
        int row_base = r * cols;

        {
            int c = 0;
            int sum = 0;
            for (int nr = r_min; nr <= r_max; ++nr) {
                int nrow = nr * cols;
                int c_min = 0;
                int c_max = (cols > 1) ? 1 : 0;
                for (int nc = c_min; nc <= c_max; ++nc) {
                    int v = src[nrow + nc];
                    unsigned int u = (unsigned int)(v < 0 ? -(long long)v : v);
                    int digits = 1;
                    while (u >= 10U) {
                        u /= 10U;
                        ++digits;
                    }
                    sum += digits;
                }
            }
            dst[row_base] = sum;
        }

        if (cols > 2) {
            int c = 1;
            int interior_end = cols - 1;
            while (c < interior_end) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));
                vint32m1_t acc = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

                for (int nr = r_min; nr <= r_max; ++nr) {
                    int nrow = nr * cols;
                    const int32_t *base = (const int32_t *)(src + nrow + c);

                    vint32m1_t v_l = __riscv_vle32_v_i32m1(base - 1, vl);
                    vint32m1_t v_c = __riscv_vle32_v_i32m1(base, vl);
                    vint32m1_t v_r = __riscv_vle32_v_i32m1(base + 1, vl);

                    {
                        vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(v_l, 0, vl);
                        vint32m1_t vneg = __riscv_vneg_v_i32m1(v_l, vl);
                        vint32m1_t a = __riscv_vmerge_vvm_i32m1(v_l, vneg, m_neg, vl);

                        vint32m1_t digits = __riscv_vmv_v_x_i32m1(1, vl);
                        vbool32_t m;
                        vint32m1_t inc;

                        m = __riscv_vmsgt_vx_i32m1_b32(a, 9, vl);
                        inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
                        digits = __riscv_vadd_vv_i32m1(digits, inc, vl);

                        m = __riscv_vmsgt_vx_i32m1_b32(a, 99, vl);
                        inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
                        digits = __riscv_vadd_vv_i32m1(digits, inc, vl);

                        m = __riscv_vmsgt_vx_i32m1_b32(a, 999, vl);
                        inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
                        digits = __riscv_vadd_vv_i32m1(digits, inc, vl);

                        m = __riscv_vmsgt_vx_i32m1_b32(a, 9999, vl);
                        inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
                        digits = __riscv_vadd_vv_i32m1(digits, inc, vl);

                        m = __riscv_vmsgt_vx_i32m1_b32(a, 99999, vl);
                        inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
                        digits = __riscv_vadd_vv_i32m1(digits, inc, vl);

                        m = __riscv_vmsgt_vx_i32m1_b32(a, 999999, vl);
                        inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
                        digits = __riscv_vadd_vv_i32m1(digits, inc, vl);

                        m = __riscv_vmsgt_vx_i32m1_b32(a, 9999999, vl);
                        inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
                        digits = __riscv_vadd_vv_i32m1(digits, inc, vl);

                        m = __riscv_vmsgt_vx_i32m1_b32(a, 99999999, vl);
                        inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
                        digits = __riscv_vadd_vv_i32m1(digits, inc, vl);

                        m = __riscv_vmsgt_vx_i32m1_b32(a, 999999999, vl);
                        inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
                        digits = __riscv_vadd_vv_i32m1(digits, inc, vl);

                        vbool32_t m_min = __riscv_vmslt_vx_i32m1_b32(a, 0, vl);
                        digits = __riscv_vmerge_vxm_i32m1(digits, 10, m_min, vl);

                        acc = __riscv_vadd_vv_i32m1(acc, digits, vl);
                    }

                    {
                        vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(v_c, 0, vl);
                        vint32m1_t vneg = __riscv_vneg_v_i32m1(v_c, vl);
                        vint32m1_t a = __riscv_vmerge_vvm_i32m1(v_c, vneg, m_neg, vl);

                        vint32m1_t digits = __riscv_vmv_v_x_i32m1(1, vl);
                        vbool32_t m;
                        vint32m1_t inc;

                        m = __riscv_vmsgt_vx_i32m1_b32(a, 9, vl);
                        inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
                        digits = __riscv_vadd_vv_i32m1(digits, inc, vl);

                        m = __riscv_vmsgt_vx_i32m1_b32(a, 99, vl);
                        inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
                        digits = __riscv_vadd_vv_i32m1(digits, inc, vl);

                        m = __riscv_vmsgt_vx_i32m1_b32(a, 999, vl);
                        inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
                        digits = __riscv_vadd_vv_i32m1(digits, inc, vl);

                        m = __riscv_vmsgt_vx_i32m1_b32(a, 9999, vl);
                        inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
                        digits = __riscv_vadd_vv_i32m1(digits, inc, vl);

                        m = __riscv_vmsgt_vx_i32m1_b32(a, 99999, vl);
                        inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
                        digits = __riscv_vadd_vv_i32m1(digits, inc, vl);

                        m = __riscv_vmsgt_vx_i32m1_b32(a, 999999, vl);
                        inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
                        digits = __riscv_vadd_vv_i32m1(digits, inc, vl);

                        m = __riscv_vmsgt_vx_i32m1_b32(a, 9999999, vl);
                        inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
                        digits = __riscv_vadd_vv_i32m1(digits, inc, vl);

                        m = __riscv_vmsgt_vx_i32m1_b32(a, 99999999, vl);
                        inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
                        digits = __riscv_vadd_vv_i32m1(digits, inc, vl);

                        m = __riscv_vmsgt_vx_i32m1_b32(a, 999999999, vl);
                        inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
                        digits = __riscv_vadd_vv_i32m1(digits, inc, vl);

                        vbool32_t m_min = __riscv_vmslt_vx_i32m1_b32(a, 0, vl);
                        digits = __riscv_vmerge_vxm_i32m1(digits, 10, m_min, vl);

                        acc = __riscv_vadd_vv_i32m1(acc, digits, vl);
                    }

                    {
                        vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(v_r, 0, vl);
                        vint32m1_t vneg = __riscv_vneg_v_i32m1(v_r, vl);
                        vint32m1_t a = __riscv_vmerge_vvm_i32m1(v_r, vneg, m_neg, vl);

                        vint32m1_t digits = __riscv_vmv_v_x_i32m1(1, vl);
                        vbool32_t m;
                        vint32m1_t inc;

                        m = __riscv_vmsgt_vx_i32m1_b32(a, 9, vl);
                        inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
                        digits = __riscv_vadd_vv_i32m1(digits, inc, vl);

                        m = __riscv_vmsgt_vx_i32m1_b32(a, 99, vl);
                        inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
                        digits = __riscv_vadd_vv_i32m1(digits, inc, vl);

                        m = __riscv_vmsgt_vx_i32m1_b32(a, 999, vl);
                        inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
                        digits = __riscv_vadd_vv_i32m1(digits, inc, vl);

                        m = __riscv_vmsgt_vx_i32m1_b32(a, 9999, vl);
                        inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
                        digits = __riscv_vadd_vv_i32m1(digits, inc, vl);

                        m = __riscv_vmsgt_vx_i32m1_b32(a, 99999, vl);
                        inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
                        digits = __riscv_vadd_vv_i32m1(digits, inc, vl);

                        m = __riscv_vmsgt_vx_i32m1_b32(a, 999999, vl);
                        inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
                        digits = __riscv_vadd_vv_i32m1(digits, inc, vl);

                        m = __riscv_vmsgt_vx_i32m1_b32(a, 9999999, vl);
                        inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
                        digits = __riscv_vadd_vv_i32m1(digits, inc, vl);

                        m = __riscv_vmsgt_vx_i32m1_b32(a, 99999999, vl);
                        inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
                        digits = __riscv_vadd_vv_i32m1(digits, inc, vl);

                        m = __riscv_vmsgt_vx_i32m1_b32(a, 999999999, vl);
                        inc = __riscv_vmerge_vxm_i32m1(vzero, 1, m, vl);
                        digits = __riscv_vadd_vv_i32m1(digits, inc, vl);

                        vbool32_t m_min = __riscv_vmslt_vx_i32m1_b32(a, 0, vl);
                        digits = __riscv_vmerge_vxm_i32m1(digits, 10, m_min, vl);

                        acc = __riscv_vadd_vv_i32m1(acc, digits, vl);
                    }
                }

                __riscv_vse32_v_i32m1((int32_t *)(dst + row_base + c), acc, vl);
                c += (int)vl;
            }
        }

        if (cols > 1) {
            int c = cols - 1;
            int sum = 0;
            for (int nr = r_min; nr <= r_max; ++nr) {
                int nrow = nr * cols;
                int c_min = (cols > 1) ? (cols - 2) : 0;
                int c_max = cols - 1;
                for (int nc = c_min; nc <= c_max; ++nc) {
                    int v = src[nrow + nc];
                    unsigned int u = (unsigned int)(v < 0 ? -(long long)v : v);
                    int digits = 1;
                    while (u >= 10U) {
                        u /= 10U;
                        ++digits;
                    }
                    sum += digits;
                }
            }
            dst[row_base + c] = sum;
        }
    }
}
