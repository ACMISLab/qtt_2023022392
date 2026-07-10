/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2483
 * Dataset record id: teacher::codenet_59fe579c0398c3f4_variant_b::grounded_direct_v1
 * sample_id: codenet_59fe579c0398c3f4_variant_b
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
int fission_matrix_partition_stencil(const int *src, int rows, int cols, int pivot, int *tmp, int *dst) {
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    int swaps = 0;
    int total = rows * cols;
    int i = 0;
    while (i < total) {
        dst[i] = 0;
        i++;
    }

    int r = 0;
    while (r < rows) {
        int base = r * cols;
        int c = 0;
        while (c < cols) {
            tmp[base + c] = src[base + c];
            c++;
        }

        int lp = 0;
        int rp = cols - 1;
        while (lp <= rp) {
            while (lp <= rp && tmp[base + lp] <= pivot) {
                lp++;
            }
            while (lp <= rp && tmp[base + rp] > pivot) {
                rp--;
            }
            if (lp < rp) {
                int t = tmp[base + lp];
                tmp[base + lp] = tmp[base + rp];
                tmp[base + rp] = t;
                lp++;
                rp--;
                swaps++;
            }
        }
        r++;
    }

    int br = 1;
    while (br < rows - 1) {
        int bc = 1;
        int r_end = br + 2;
        if (r_end > rows - 1) {
            r_end = rows - 1;
        }

        while (bc < cols - 1) {
            int c_end = bc + 2;
            if (c_end > cols - 1) {
                c_end = cols - 1;
            }

            int rr = br;
            while (rr < r_end) {
                int cc = bc;
                while (cc < c_end) {
                    int sum = 0;
                    int nr = rr - 1;
                    while (nr <= rr + 1) {
                        int nc = cc - 1;
                        while (nc <= cc + 1) {
                            sum += tmp[nr * cols + nc];
                            nc++;
                        }
                        nr++;
                    }
                    dst[rr * cols + cc] = sum;
                    cc++;
                }
                rr++;
            }
            bc += 2;
        }
        br += 2;
    }

    return swaps;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int fission_matrix_partition_stencil(const int *src, int rows, int cols, int pivot, int *tmp, int *dst)
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }

    int swaps = 0;
    int total = rows * cols;
    const int32_t *src32 = (const int32_t *)src;
    int32_t *tmp32 = (int32_t *)tmp;
    int32_t *dst32 = (int32_t *)dst;

    int i = 0;
    while (i < total) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(dst32 + i, vz, vl);
        i += (int)vl;
    }

    int r = 0;
    while (r < rows) {
        int base = r * cols;

        int c = 0;
        while (c < cols) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vsrc = __riscv_vle32_v_i32m1(src32 + base + c, vl);
            __riscv_vse32_v_i32m1(tmp32 + base + c, vsrc, vl);
            c += (int)vl;
        }

        int lp = 0;
        int rp = cols - 1;
        while (lp <= rp) {
            while (lp <= rp && tmp[base + lp] <= pivot) {
                lp++;
            }
            while (lp <= rp && tmp[base + rp] > pivot) {
                rp--;
            }
            if (lp < rp) {
                int t = tmp[base + lp];
                tmp[base + lp] = tmp[base + rp];
                tmp[base + rp] = t;
                lp++;
                rp--;
                swaps++;
            }
        }

        r++;
    }

    int br = 1;
    while (br < rows - 1) {
        int bc = 1;
        int r_end = br + 2;
        if (r_end > rows - 1) {
            r_end = rows - 1;
        }

        while (bc < cols - 1) {
            int c_end = bc + 2;
            if (c_end > cols - 1) {
                c_end = cols - 1;
            }

            int rr = br;
            while (rr < r_end) {
                int cc = bc;
                while (cc < c_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(c_end - cc));

                    const int32_t *rowm1 = tmp32 + (rr - 1) * cols + (cc - 1);
                    const int32_t *row0 = tmp32 + rr * cols + (cc - 1);
                    const int32_t *rowp1 = tmp32 + (rr + 1) * cols + (cc - 1);

                    vint32m1_t a0 = __riscv_vle32_v_i32m1(rowm1, vl);
                    vint32m1_t a1 = __riscv_vle32_v_i32m1(rowm1 + 1, vl);
                    vint32m1_t a2 = __riscv_vle32_v_i32m1(rowm1 + 2, vl);

                    vint32m1_t b0 = __riscv_vle32_v_i32m1(row0, vl);
                    vint32m1_t b1 = __riscv_vle32_v_i32m1(row0 + 1, vl);
                    vint32m1_t b2 = __riscv_vle32_v_i32m1(row0 + 2, vl);

                    vint32m1_t c0 = __riscv_vle32_v_i32m1(rowp1, vl);
                    vint32m1_t c1 = __riscv_vle32_v_i32m1(rowp1 + 1, vl);
                    vint32m1_t c2 = __riscv_vle32_v_i32m1(rowp1 + 2, vl);

                    vint32m1_t sum = __riscv_vadd_vv_i32m1(a0, a1, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, a2, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, b0, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, b1, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, b2, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, c0, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, c1, vl);
                    sum = __riscv_vadd_vv_i32m1(sum, c2, vl);

                    __riscv_vse32_v_i32m1(dst32 + rr * cols + cc, sum, vl);
                    cc += (int)vl;
                }
                rr++;
            }

            bc += 2;
        }

        br += 2;
    }

    return swaps;
}
