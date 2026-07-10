/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6605
 * Dataset record id: teacher::codenet_009708c576c8f370_variant_b::grounded_direct_v1
 * sample_id: codenet_009708c576c8f370_variant_b
 * split: val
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
void neighborhood_digit_sum(int rows, int cols, const int src[rows][cols], int dst[rows][cols]) {
    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int total = 0;
            int dr = -1;
            while (dr <= 1) {
                int rr = r + dr;
                if (rr >= 0 && rr < rows) {
                    int dc = -1;
                    while (dc <= 1) {
                        int cc = c + dc;
                        if (cc >= 0 && cc < cols) {
                            long long v = src[rr][cc];
                            if (v < 0) {
                                v = -v;
                            }
                            int digits = 1;
                            while (v >= 10) {
                                v /= 10;
                                digits++;
                            }
                            total += digits;
                        }
                        dc++;
                    }
                }
                dr++;
            }
            dst[r][c] = total;
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void neighborhood_digit_sum(int rows, int cols, const int src[rows][cols], int dst[rows][cols])
{
    if ((const void *)src == (const void *)dst) {
        int r = 0;
        while (r < rows) {
            int c = 0;
            while (c < cols) {
                int total = 0;
                int dr = -1;
                while (dr <= 1) {
                    int rr = r + dr;
                    if (rr >= 0 && rr < rows) {
                        int dc = -1;
                        while (dc <= 1) {
                            int cc = c + dc;
                            if (cc >= 0 && cc < cols) {
                                long long v = (long long)src[rr][cc];
                                if (v < 0) v = -v;
                                int digits = 1;
                                while (v >= 10) {
                                    v /= 10;
                                    digits++;
                                }
                                total += digits;
                            }
                            dc++;
                        }
                    }
                    dr++;
                }
                dst[r][c] = total;
                c++;
            }
            r++;
        }
        return;
    }

    if (rows < 3 || cols < 3) {
        int r = 0;
        while (r < rows) {
            int c = 0;
            while (c < cols) {
                int total = 0;
                int dr = -1;
                while (dr <= 1) {
                    int rr = r + dr;
                    if (rr >= 0 && rr < rows) {
                        int dc = -1;
                        while (dc <= 1) {
                            int cc = c + dc;
                            if (cc >= 0 && cc < cols) {
                                long long v = (long long)src[rr][cc];
                                if (v < 0) v = -v;
                                int digits = 1;
                                while (v >= 10) {
                                    v /= 10;
                                    digits++;
                                }
                                total += digits;
                            }
                            dc++;
                        }
                    }
                    dr++;
                }
                dst[r][c] = total;
                c++;
            }
            r++;
        }
        return;
    }

    {
        int c = 0;
        while (c < cols) {
            int total = 0;
            int dr = 0;
            while (dr <= 1) {
                int rr = dr;
                int dc = -1;
                while (dc <= 1) {
                    int cc = c + dc;
                    if (cc >= 0 && cc < cols) {
                        long long v = (long long)src[rr][cc];
                        if (v < 0) v = -v;
                        int digits = 1;
                        while (v >= 10) {
                            v /= 10;
                            digits++;
                        }
                        total += digits;
                    }
                    dc++;
                }
                dr++;
            }
            dst[0][c] = total;
            c++;
        }
    }

    {
        int c = 0;
        while (c < cols) {
            int total = 0;
            int dr = -1;
            while (dr <= 0) {
                int rr = (rows - 1) + dr;
                int dc = -1;
                while (dc <= 1) {
                    int cc = c + dc;
                    if (cc >= 0 && cc < cols) {
                        long long v = (long long)src[rr][cc];
                        if (v < 0) v = -v;
                        int digits = 1;
                        while (v >= 10) {
                            v /= 10;
                            digits++;
                        }
                        total += digits;
                    }
                    dc++;
                }
                dr++;
            }
            dst[rows - 1][c] = total;
            c++;
        }
    }

    int r = 1;
    while (r < rows - 1) {
        {
            int total = 0;
            int dr = -1;
            while (dr <= 1) {
                int rr = r + dr;
                int dc = 0;
                while (dc <= 1) {
                    int cc = dc;
                    long long v = (long long)src[rr][cc];
                    if (v < 0) v = -v;
                    int digits = 1;
                    while (v >= 10) {
                        v /= 10;
                        digits++;
                    }
                    total += digits;
                    dc++;
                }
                dr++;
            }
            dst[r][0] = total;
        }

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));

            const int *row0 = &src[r - 1][0];
            const int *row1 = &src[r][0];
            const int *row2 = &src[r + 1][0];

            vint32m1_t a0 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + (c - 1)), vl);
            vint32m1_t a1 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + c), vl);
            vint32m1_t a2 = __riscv_vle32_v_i32m1((const int32_t *)(row0 + (c + 1)), vl);
            vint32m1_t b0 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + (c - 1)), vl);
            vint32m1_t b1 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + c), vl);
            vint32m1_t b2 = __riscv_vle32_v_i32m1((const int32_t *)(row1 + (c + 1)), vl);
            vint32m1_t c0 = __riscv_vle32_v_i32m1((const int32_t *)(row2 + (c - 1)), vl);
            vint32m1_t c1 = __riscv_vle32_v_i32m1((const int32_t *)(row2 + c), vl);
            vint32m1_t c2 = __riscv_vle32_v_i32m1((const int32_t *)(row2 + (c + 1)), vl);

            vint32m1_t total = __riscv_vmv_v_x_i32m1(0, vl);

            {
                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(a0, 0, vl);
                vint32m1_t vneg = __riscv_vneg_v_i32m1(a0, vl);
                vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(a0, vneg, mneg, vl);
                vbool32_t mmin = __riscv_vmseq_vx_i32m1_b32(a0, (int32_t)0x80000000u, vl);
                vint32m1_t digits = __riscv_vmv_v_x_i32m1(1, vl);
                vbool32_t m;
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 10, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 100, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 1000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 10000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 100000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 1000000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 10000000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 100000000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 1000000000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                vint32m1_t ten = __riscv_vmv_v_x_i32m1(10, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, ten, mmin, vl);
                total = __riscv_vadd_vv_i32m1(total, digits, vl);
            }

            {
                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(a1, 0, vl);
                vint32m1_t vneg = __riscv_vneg_v_i32m1(a1, vl);
                vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(a1, vneg, mneg, vl);
                vbool32_t mmin = __riscv_vmseq_vx_i32m1_b32(a1, (int32_t)0x80000000u, vl);
                vint32m1_t digits = __riscv_vmv_v_x_i32m1(1, vl);
                vbool32_t m;
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 10, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 100, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 1000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 10000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 100000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 1000000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 10000000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 100000000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 1000000000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                vint32m1_t ten = __riscv_vmv_v_x_i32m1(10, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, ten, mmin, vl);
                total = __riscv_vadd_vv_i32m1(total, digits, vl);
            }

            {
                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(a2, 0, vl);
                vint32m1_t vneg = __riscv_vneg_v_i32m1(a2, vl);
                vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(a2, vneg, mneg, vl);
                vbool32_t mmin = __riscv_vmseq_vx_i32m1_b32(a2, (int32_t)0x80000000u, vl);
                vint32m1_t digits = __riscv_vmv_v_x_i32m1(1, vl);
                vbool32_t m;
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 10, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 100, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 1000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 10000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 100000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 1000000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 10000000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 100000000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 1000000000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                vint32m1_t ten = __riscv_vmv_v_x_i32m1(10, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, ten, mmin, vl);
                total = __riscv_vadd_vv_i32m1(total, digits, vl);
            }

            {
                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(b0, 0, vl);
                vint32m1_t vneg = __riscv_vneg_v_i32m1(b0, vl);
                vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(b0, vneg, mneg, vl);
                vbool32_t mmin = __riscv_vmseq_vx_i32m1_b32(b0, (int32_t)0x80000000u, vl);
                vint32m1_t digits = __riscv_vmv_v_x_i32m1(1, vl);
                vbool32_t m;
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 10, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 100, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 1000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 10000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 100000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 1000000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 10000000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 100000000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 1000000000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                vint32m1_t ten = __riscv_vmv_v_x_i32m1(10, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, ten, mmin, vl);
                total = __riscv_vadd_vv_i32m1(total, digits, vl);
            }

            {
                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(b1, 0, vl);
                vint32m1_t vneg = __riscv_vneg_v_i32m1(b1, vl);
                vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(b1, vneg, mneg, vl);
                vbool32_t mmin = __riscv_vmseq_vx_i32m1_b32(b1, (int32_t)0x80000000u, vl);
                vint32m1_t digits = __riscv_vmv_v_x_i32m1(1, vl);
                vbool32_t m;
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 10, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 100, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 1000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 10000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 100000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 1000000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 10000000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 100000000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 1000000000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                vint32m1_t ten = __riscv_vmv_v_x_i32m1(10, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, ten, mmin, vl);
                total = __riscv_vadd_vv_i32m1(total, digits, vl);
            }

            {
                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(b2, 0, vl);
                vint32m1_t vneg = __riscv_vneg_v_i32m1(b2, vl);
                vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(b2, vneg, mneg, vl);
                vbool32_t mmin = __riscv_vmseq_vx_i32m1_b32(b2, (int32_t)0x80000000u, vl);
                vint32m1_t digits = __riscv_vmv_v_x_i32m1(1, vl);
                vbool32_t m;
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 10, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 100, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 1000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 10000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 100000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 1000000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 10000000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 100000000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 1000000000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                vint32m1_t ten = __riscv_vmv_v_x_i32m1(10, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, ten, mmin, vl);
                total = __riscv_vadd_vv_i32m1(total, digits, vl);
            }

            {
                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(c0, 0, vl);
                vint32m1_t vneg = __riscv_vneg_v_i32m1(c0, vl);
                vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(c0, vneg, mneg, vl);
                vbool32_t mmin = __riscv_vmseq_vx_i32m1_b32(c0, (int32_t)0x80000000u, vl);
                vint32m1_t digits = __riscv_vmv_v_x_i32m1(1, vl);
                vbool32_t m;
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 10, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 100, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 1000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 10000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 100000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 1000000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 10000000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 100000000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 1000000000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                vint32m1_t ten = __riscv_vmv_v_x_i32m1(10, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, ten, mmin, vl);
                total = __riscv_vadd_vv_i32m1(total, digits, vl);
            }

            {
                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(c1, 0, vl);
                vint32m1_t vneg = __riscv_vneg_v_i32m1(c1, vl);
                vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(c1, vneg, mneg, vl);
                vbool32_t mmin = __riscv_vmseq_vx_i32m1_b32(c1, (int32_t)0x80000000u, vl);
                vint32m1_t digits = __riscv_vmv_v_x_i32m1(1, vl);
                vbool32_t m;
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 10, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 100, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 1000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 10000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 100000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 1000000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 10000000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 100000000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 1000000000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                vint32m1_t ten = __riscv_vmv_v_x_i32m1(10, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, ten, mmin, vl);
                total = __riscv_vadd_vv_i32m1(total, digits, vl);
            }

            {
                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(c2, 0, vl);
                vint32m1_t vneg = __riscv_vneg_v_i32m1(c2, vl);
                vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(c2, vneg, mneg, vl);
                vbool32_t mmin = __riscv_vmseq_vx_i32m1_b32(c2, (int32_t)0x80000000u, vl);
                vint32m1_t digits = __riscv_vmv_v_x_i32m1(1, vl);
                vbool32_t m;
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 10, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 100, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 1000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 10000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 100000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 1000000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 10000000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 100000000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                m = __riscv_vmsge_vx_i32m1_b32(vabs, 1000000000, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, __riscv_vadd_vx_i32m1(digits, 1, vl), m, vl);
                vint32m1_t ten = __riscv_vmv_v_x_i32m1(10, vl);
                digits = __riscv_vmerge_vvm_i32m1(digits, ten, mmin, vl);
                total = __riscv_vadd_vv_i32m1(total, digits, vl);
            }

            __riscv_vse32_v_i32m1((int32_t *)&dst[r][c], total, vl);
            c += (int)vl;
        }

        {
            int total = 0;
            int dr = -1;
            while (dr <= 1) {
                int rr = r + dr;
                int dc = -1;
                while (dc <= 0) {
                    int cc = (cols - 1) + dc;
                    long long v = (long long)src[rr][cc];
                    if (v < 0) v = -v;
                    int digits = 1;
                    while (v >= 10) {
                        v /= 10;
                        digits++;
                    }
                    total += digits;
                    dc++;
                }
                dr++;
            }
            dst[r][cols - 1] = total;
        }

        r++;
    }
}
