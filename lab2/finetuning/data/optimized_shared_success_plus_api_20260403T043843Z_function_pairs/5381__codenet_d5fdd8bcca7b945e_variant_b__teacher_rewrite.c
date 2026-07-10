/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5381
 * Dataset record id: teacher::codenet_d5fdd8bcca7b945e_variant_b::grounded_direct_v1
 * sample_id: codenet_d5fdd8bcca7b945e_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
void compute_digit_window_sums(int rows, int cols, const int src[rows][cols], int dst[rows][cols])
{
    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int sum = 0;
            int rr = r - 1;
            while (rr <= r + 1) {
                if (rr >= 0 && rr < rows) {
                    int cc = c - 1;
                    while (cc <= c + 1) {
                        if (cc >= 0 && cc < cols) {
                            long long value = src[rr][cc];
                            if (value < 0) {
                                value = -value;
                            }
                            int digits = 1;
                            while (value >= 10) {
                                value /= 10;
                                digits++;
                            }
                            sum += digits;
                        }
                        cc++;
                    }
                }
                rr++;
            }
            dst[r][c] = sum;
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compute_digit_window_sums(int rows, int cols, const int src[rows][cols], int dst[rows][cols])
{
    for (int r = 0; r < rows; ++r) {
        if (cols <= 0) {
            continue;
        }

        if (cols == 1) {
            int sum = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                if (rr >= 0 && rr < rows) {
                    long long value = src[rr][0];
                    if (value < 0) {
                        value = -value;
                    }
                    int digits = 1;
                    while (value >= 10) {
                        value /= 10;
                        digits++;
                    }
                    sum += digits;
                }
            }
            dst[r][0] = sum;
            continue;
        }

        {
            int c = 0;
            int sum = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                if (rr >= 0 && rr < rows) {
                    for (int cc = c - 1; cc <= c + 1; ++cc) {
                        if (cc >= 0 && cc < cols) {
                            long long value = src[rr][cc];
                            if (value < 0) {
                                value = -value;
                            }
                            int digits = 1;
                            while (value >= 10) {
                                value /= 10;
                                digits++;
                            }
                            sum += digits;
                        }
                    }
                }
            }
            dst[r][c] = sum;
        }

        for (int c = 1; c < cols - 1; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - c));
            vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

            for (int rr = r - 1; rr <= r + 1; ++rr) {
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                const int *row = &src[rr][0];
                vint32m1_t vleft = __riscv_vle32_v_i32m1(row + (c - 1), vl);
                vint32m1_t vcent = __riscv_vle32_v_i32m1(row + c, vl);
                vint32m1_t vright = __riscv_vle32_v_i32m1(row + (c + 1), vl);

                vbool32_t nleft = __riscv_vmslt_vx_i32m1_b32(vleft, 0, vl);
                vbool32_t ncent = __riscv_vmslt_vx_i32m1_b32(vcent, 0, vl);
                vbool32_t nright = __riscv_vmslt_vx_i32m1_b32(vright, 0, vl);

                vint32m1_t aleft = __riscv_vmerge_vvm_i32m1(vleft, __riscv_vneg_v_i32m1(vleft, vl), nleft, vl);
                vint32m1_t acent = __riscv_vmerge_vvm_i32m1(vcent, __riscv_vneg_v_i32m1(vcent, vl), ncent, vl);
                vint32m1_t aright = __riscv_vmerge_vvm_i32m1(vright, __riscv_vneg_v_i32m1(vright, vl), nright, vl);

                vbool32_t mleft_bad = __riscv_vmslt_vx_i32m1_b32(aleft, 0, vl);
                vbool32_t mcent_bad = __riscv_vmslt_vx_i32m1_b32(acent, 0, vl);
                vbool32_t mright_bad = __riscv_vmslt_vx_i32m1_b32(aright, 0, vl);

                aleft = __riscv_vmerge_vxm_i32m1(aleft, 2147483647, mleft_bad, vl);
                acent = __riscv_vmerge_vxm_i32m1(acent, 2147483647, mcent_bad, vl);
                aright = __riscv_vmerge_vxm_i32m1(aright, 2147483647, mright_bad, vl);

                vint32m1_t digits_left = __riscv_vmv_v_x_i32m1(1, vl);
                vint32m1_t digits_cent = __riscv_vmv_v_x_i32m1(1, vl);
                vint32m1_t digits_right = __riscv_vmv_v_x_i32m1(1, vl);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);

                vbool32_t ml = __riscv_vmsge_vx_i32m1_b32(aleft, 10, vl);
                vbool32_t mc = __riscv_vmsge_vx_i32m1_b32(acent, 10, vl);
                vbool32_t mr = __riscv_vmsge_vx_i32m1_b32(aright, 10, vl);
                digits_left = __riscv_vadd_vv_i32m1(digits_left, __riscv_vmerge_vxm_i32m1(vzero, 1, ml, vl), vl);
                digits_cent = __riscv_vadd_vv_i32m1(digits_cent, __riscv_vmerge_vxm_i32m1(vzero, 1, mc, vl), vl);
                digits_right = __riscv_vadd_vv_i32m1(digits_right, __riscv_vmerge_vxm_i32m1(vzero, 1, mr, vl), vl);

                ml = __riscv_vmsge_vx_i32m1_b32(aleft, 100, vl);
                mc = __riscv_vmsge_vx_i32m1_b32(acent, 100, vl);
                mr = __riscv_vmsge_vx_i32m1_b32(aright, 100, vl);
                digits_left = __riscv_vadd_vv_i32m1(digits_left, __riscv_vmerge_vxm_i32m1(vzero, 1, ml, vl), vl);
                digits_cent = __riscv_vadd_vv_i32m1(digits_cent, __riscv_vmerge_vxm_i32m1(vzero, 1, mc, vl), vl);
                digits_right = __riscv_vadd_vv_i32m1(digits_right, __riscv_vmerge_vxm_i32m1(vzero, 1, mr, vl), vl);

                ml = __riscv_vmsge_vx_i32m1_b32(aleft, 1000, vl);
                mc = __riscv_vmsge_vx_i32m1_b32(acent, 1000, vl);
                mr = __riscv_vmsge_vx_i32m1_b32(aright, 1000, vl);
                digits_left = __riscv_vadd_vv_i32m1(digits_left, __riscv_vmerge_vxm_i32m1(vzero, 1, ml, vl), vl);
                digits_cent = __riscv_vadd_vv_i32m1(digits_cent, __riscv_vmerge_vxm_i32m1(vzero, 1, mc, vl), vl);
                digits_right = __riscv_vadd_vv_i32m1(digits_right, __riscv_vmerge_vxm_i32m1(vzero, 1, mr, vl), vl);

                ml = __riscv_vmsge_vx_i32m1_b32(aleft, 10000, vl);
                mc = __riscv_vmsge_vx_i32m1_b32(acent, 10000, vl);
                mr = __riscv_vmsge_vx_i32m1_b32(aright, 10000, vl);
                digits_left = __riscv_vadd_vv_i32m1(digits_left, __riscv_vmerge_vxm_i32m1(vzero, 1, ml, vl), vl);
                digits_cent = __riscv_vadd_vv_i32m1(digits_cent, __riscv_vmerge_vxm_i32m1(vzero, 1, mc, vl), vl);
                digits_right = __riscv_vadd_vv_i32m1(digits_right, __riscv_vmerge_vxm_i32m1(vzero, 1, mr, vl), vl);

                ml = __riscv_vmsge_vx_i32m1_b32(aleft, 100000, vl);
                mc = __riscv_vmsge_vx_i32m1_b32(acent, 100000, vl);
                mr = __riscv_vmsge_vx_i32m1_b32(aright, 100000, vl);
                digits_left = __riscv_vadd_vv_i32m1(digits_left, __riscv_vmerge_vxm_i32m1(vzero, 1, ml, vl), vl);
                digits_cent = __riscv_vadd_vv_i32m1(digits_cent, __riscv_vmerge_vxm_i32m1(vzero, 1, mc, vl), vl);
                digits_right = __riscv_vadd_vv_i32m1(digits_right, __riscv_vmerge_vxm_i32m1(vzero, 1, mr, vl), vl);

                ml = __riscv_vmsge_vx_i32m1_b32(aleft, 1000000, vl);
                mc = __riscv_vmsge_vx_i32m1_b32(acent, 1000000, vl);
                mr = __riscv_vmsge_vx_i32m1_b32(aright, 1000000, vl);
                digits_left = __riscv_vadd_vv_i32m1(digits_left, __riscv_vmerge_vxm_i32m1(vzero, 1, ml, vl), vl);
                digits_cent = __riscv_vadd_vv_i32m1(digits_cent, __riscv_vmerge_vxm_i32m1(vzero, 1, mc, vl), vl);
                digits_right = __riscv_vadd_vv_i32m1(digits_right, __riscv_vmerge_vxm_i32m1(vzero, 1, mr, vl), vl);

                ml = __riscv_vmsge_vx_i32m1_b32(aleft, 10000000, vl);
                mc = __riscv_vmsge_vx_i32m1_b32(acent, 10000000, vl);
                mr = __riscv_vmsge_vx_i32m1_b32(aright, 10000000, vl);
                digits_left = __riscv_vadd_vv_i32m1(digits_left, __riscv_vmerge_vxm_i32m1(vzero, 1, ml, vl), vl);
                digits_cent = __riscv_vadd_vv_i32m1(digits_cent, __riscv_vmerge_vxm_i32m1(vzero, 1, mc, vl), vl);
                digits_right = __riscv_vadd_vv_i32m1(digits_right, __riscv_vmerge_vxm_i32m1(vzero, 1, mr, vl), vl);

                ml = __riscv_vmsge_vx_i32m1_b32(aleft, 100000000, vl);
                mc = __riscv_vmsge_vx_i32m1_b32(acent, 100000000, vl);
                mr = __riscv_vmsge_vx_i32m1_b32(aright, 100000000, vl);
                digits_left = __riscv_vadd_vv_i32m1(digits_left, __riscv_vmerge_vxm_i32m1(vzero, 1, ml, vl), vl);
                digits_cent = __riscv_vadd_vv_i32m1(digits_cent, __riscv_vmerge_vxm_i32m1(vzero, 1, mc, vl), vl);
                digits_right = __riscv_vadd_vv_i32m1(digits_right, __riscv_vmerge_vxm_i32m1(vzero, 1, mr, vl), vl);

                ml = __riscv_vmsge_vx_i32m1_b32(aleft, 1000000000, vl);
                mc = __riscv_vmsge_vx_i32m1_b32(acent, 1000000000, vl);
                mr = __riscv_vmsge_vx_i32m1_b32(aright, 1000000000, vl);
                digits_left = __riscv_vadd_vv_i32m1(digits_left, __riscv_vmerge_vxm_i32m1(vzero, 1, ml, vl), vl);
                digits_cent = __riscv_vadd_vv_i32m1(digits_cent, __riscv_vmerge_vxm_i32m1(vzero, 1, mc, vl), vl);
                digits_right = __riscv_vadd_vv_i32m1(digits_right, __riscv_vmerge_vxm_i32m1(vzero, 1, mr, vl), vl);

                vint32m1_t vrow_sum = __riscv_vadd_vv_i32m1(digits_left, digits_cent, vl);
                vrow_sum = __riscv_vadd_vv_i32m1(vrow_sum, digits_right, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vrow_sum, vl);
            }

            __riscv_vse32_v_i32m1(&dst[r][c], vsum, vl);
            c += (int)vl;
        }

        {
            int c = cols - 1;
            int sum = 0;
            for (int rr = r - 1; rr <= r + 1; ++rr) {
                if (rr >= 0 && rr < rows) {
                    for (int cc = c - 1; cc <= c + 1; ++cc) {
                        if (cc >= 0 && cc < cols) {
                            long long value = src[rr][cc];
                            if (value < 0) {
                                value = -value;
                            }
                            int digits = 1;
                            while (value >= 10) {
                                value /= 10;
                                digits++;
                            }
                            sum += digits;
                        }
                    }
                }
            }
            dst[r][c] = sum;
        }
    }
}
