/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1524
 * Dataset record id: teacher::codenet_3677440a84adb497_variant_b::grounded_direct_v1
 * sample_id: codenet_3677440a84adb497_variant_b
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
int neighborhood_digit_accumulate(const int *matrix, int rows, int cols, int *out) {
    if (matrix == 0 || out == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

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
                            long long x = matrix[rr * cols + cc];
                            if (x < 0) {
                                x = -x;
                            }

                            int digit = 0;
                            if (x == 0) {
                                digit = 1;
                            } else {
                                while (x != 0) {
                                    x = x / 10;
                                    digit++;
                                }
                            }

                            sum += digit;
                        }
                        cc++;
                    }
                }
                rr++;
            }
            out[r * cols + c] = sum;
            c++;
        }
        r++;
    }

    return rows * cols;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_digit_accumulate(const int *matrix, int rows, int cols, int *out)
{
    if (matrix == 0 || out == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int32_t buf0[cols];
    int32_t buf1[cols];
    int32_t buf2[cols];

    int32_t *above = buf0;
    int32_t *mid = buf1;
    int32_t *below = buf2;

    {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            __riscv_vse32_v_i32m1(above + c, __riscv_vmv_v_x_i32m1(0, vl), vl);
            c += (int)vl;
        }
    }

    {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(matrix + c), vl);

            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vl);
            vint32m1_t vneg = __riscv_vneg_v_i32m1(vx, vl);
            vint32m1_t vabs_i32 = __riscv_vmerge_vvm_i32m1(vx, vneg, mneg, vl);
            vuint32m1_t uabs = __riscv_vreinterpret_v_i32m1_u32m1(vabs_i32);

            vint32m1_t vdig = __riscv_vmv_v_x_i32m1(1, vl);
            vdig = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(uabs, 10u, vl), vdig, 1, vl);
            vdig = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(uabs, 100u, vl), vdig, 1, vl);
            vdig = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(uabs, 1000u, vl), vdig, 1, vl);
            vdig = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(uabs, 10000u, vl), vdig, 1, vl);
            vdig = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(uabs, 100000u, vl), vdig, 1, vl);
            vdig = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(uabs, 1000000u, vl), vdig, 1, vl);
            vdig = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(uabs, 10000000u, vl), vdig, 1, vl);
            vdig = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(uabs, 100000000u, vl), vdig, 1, vl);
            vdig = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(uabs, 1000000000u, vl), vdig, 1, vl);

            __riscv_vse32_v_i32m1(mid + c, vdig, vl);
            c += (int)vl;
        }
    }

    if (rows > 1) {
        const int *rowp = matrix + cols;
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(rowp + c), vl);

            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vl);
            vint32m1_t vneg = __riscv_vneg_v_i32m1(vx, vl);
            vint32m1_t vabs_i32 = __riscv_vmerge_vvm_i32m1(vx, vneg, mneg, vl);
            vuint32m1_t uabs = __riscv_vreinterpret_v_i32m1_u32m1(vabs_i32);

            vint32m1_t vdig = __riscv_vmv_v_x_i32m1(1, vl);
            vdig = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(uabs, 10u, vl), vdig, 1, vl);
            vdig = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(uabs, 100u, vl), vdig, 1, vl);
            vdig = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(uabs, 1000u, vl), vdig, 1, vl);
            vdig = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(uabs, 10000u, vl), vdig, 1, vl);
            vdig = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(uabs, 100000u, vl), vdig, 1, vl);
            vdig = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(uabs, 1000000u, vl), vdig, 1, vl);
            vdig = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(uabs, 10000000u, vl), vdig, 1, vl);
            vdig = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(uabs, 100000000u, vl), vdig, 1, vl);
            vdig = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(uabs, 1000000000u, vl), vdig, 1, vl);

            __riscv_vse32_v_i32m1(below + c, vdig, vl);
            c += (int)vl;
        }
    } else {
        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            __riscv_vse32_v_i32m1(below + c, __riscv_vmv_v_x_i32m1(0, vl), vl);
            c += (int)vl;
        }
    }

    for (int r = 0; r < rows; r++) {
        int *out_row = out + r * cols;

        if (cols == 1) {
            int sum = above[0] + mid[0] + below[0];
            out_row[0] = sum;
        } else if (cols == 2) {
            int sum0 = above[0] + above[1] + mid[0] + mid[1] + below[0] + below[1];
            int sum1 = sum0;
            out_row[0] = sum0;
            out_row[1] = sum1;
        } else {
            int sum_left = above[0] + above[1] + mid[0] + mid[1] + below[0] + below[1];
            int sum_right = above[cols - 2] + above[cols - 1] + mid[cols - 2] + mid[cols - 1] + below[cols - 2] + below[cols - 1];
            out_row[0] = sum_left;
            out_row[cols - 1] = sum_right;

            int c = 1;
            int32_t *out32 = (int32_t *)out_row;
            while (c <= cols - 2) {
                size_t n = (size_t)((cols - 2) - c + 1);
                size_t vl = __riscv_vsetvl_e32m1(n);

                vint32m1_t aL = __riscv_vle32_v_i32m1((const int32_t *)(above + c - 1), vl);
                vint32m1_t aM = __riscv_vle32_v_i32m1((const int32_t *)(above + c), vl);
                vint32m1_t aR = __riscv_vle32_v_i32m1((const int32_t *)(above + c + 1), vl);

                vint32m1_t mL = __riscv_vle32_v_i32m1((const int32_t *)(mid + c - 1), vl);
                vint32m1_t mM = __riscv_vle32_v_i32m1((const int32_t *)(mid + c), vl);
                vint32m1_t mR = __riscv_vle32_v_i32m1((const int32_t *)(mid + c + 1), vl);

                vint32m1_t bL = __riscv_vle32_v_i32m1((const int32_t *)(below + c - 1), vl);
                vint32m1_t bM = __riscv_vle32_v_i32m1((const int32_t *)(below + c), vl);
                vint32m1_t bR = __riscv_vle32_v_i32m1((const int32_t *)(below + c + 1), vl);

                vint32m1_t hA = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(aL, aM, vl), aR, vl);
                vint32m1_t hM = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(mL, mM, vl), mR, vl);
                vint32m1_t hB = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(bL, bM, vl), bR, vl);

                vint32m1_t vSum = __riscv_vadd_vv_i32m1(__riscv_vadd_vv_i32m1(hA, hM, vl), hB, vl);

                __riscv_vse32_v_i32m1((int32_t *)(out32 + c), vSum, vl);

                c += (int)vl;
            }
        }

        int32_t *tmp = above;
        above = mid;
        mid = below;
        below = tmp;

        int next_row = r + 2;
        if (next_row < rows) {
            const int *rowp = matrix + next_row * cols;
            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(rowp + c), vl);

                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vl);
                vint32m1_t vneg = __riscv_vneg_v_i32m1(vx, vl);
                vint32m1_t vabs_i32 = __riscv_vmerge_vvm_i32m1(vx, vneg, mneg, vl);
                vuint32m1_t uabs = __riscv_vreinterpret_v_i32m1_u32m1(vabs_i32);

                vint32m1_t vdig = __riscv_vmv_v_x_i32m1(1, vl);
                vdig = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(uabs, 10u, vl), vdig, 1, vl);
                vdig = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(uabs, 100u, vl), vdig, 1, vl);
                vdig = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(uabs, 1000u, vl), vdig, 1, vl);
                vdig = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(uabs, 10000u, vl), vdig, 1, vl);
                vdig = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(uabs, 100000u, vl), vdig, 1, vl);
                vdig = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(uabs, 1000000u, vl), vdig, 1, vl);
                vdig = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(uabs, 10000000u, vl), vdig, 1, vl);
                vdig = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(uabs, 100000000u, vl), vdig, 1, vl);
                vdig = __riscv_vadd_vx_i32m1_m(__riscv_vmsgeu_vx_u32m1_b32(uabs, 1000000000u, vl), vdig, 1, vl);

                __riscv_vse32_v_i32m1(below + c, vdig, vl);
                c += (int)vl;
            }
        } else {
            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                __riscv_vse32_v_i32m1(below + c, __riscv_vmv_v_x_i32m1(0, vl), vl);
                c += (int)vl;
            }
        }
    }

    return rows * cols;
}
