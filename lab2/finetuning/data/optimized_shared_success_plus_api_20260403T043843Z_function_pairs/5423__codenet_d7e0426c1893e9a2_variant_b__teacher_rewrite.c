/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5423
 * Dataset record id: teacher::codenet_d7e0426c1893e9a2_variant_b::grounded_direct_v1
 * sample_id: codenet_d7e0426c1893e9a2_variant_b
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
int build_serpentine_neighbor_matrix(const int *src, int rows, int cols, int ld, int *matrix, int *out)
{
    int r, c, k = 0;

    if (!src || !matrix || !out || rows <= 0 || cols <= 0 || ld < cols) {
        return -1;
    }

    for (r = 0; r < rows; ++r) {
        int *row_ptr = matrix + r * ld;
        if ((r & 1) == 0) {
            for (c = 0; c < cols; ++c) {
                row_ptr[c] = src[k++];
            }
        } else {
            for (c = cols - 1; c >= 0; --c) {
                row_ptr[c] = src[k++];
            }
        }
        for (c = cols; c < ld; ++c) {
            row_ptr[c] = 0;
        }
    }

    for (r = 0; r < rows; ++r) {
        const int *row_ptr = matrix + r * ld;
        int *dst_ptr = out + r * ld;
        for (c = 0; c < cols; ++c) {
            int sum = row_ptr[c];
            if (r > 0) {
                sum += matrix[(r - 1) * ld + c];
            }
            if (r + 1 < rows) {
                sum += matrix[(r + 1) * ld + c];
            }
            if (c > 0) {
                sum += row_ptr[c - 1];
            }
            if (c + 1 < cols) {
                sum += row_ptr[c + 1];
            }
            dst_ptr[c] = sum;
        }
        for (c = cols; c < ld; ++c) {
            dst_ptr[c] = 0;
        }
    }

    return k;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_serpentine_neighbor_matrix(const int *src, int rows, int cols, int ld, int *matrix, int *out)
{
    int r;
    int k = 0;

    if (!src || !matrix || !out || rows <= 0 || cols <= 0 || ld < cols) {
        return -1;
    }

    const ptrdiff_t neg_stride = -(ptrdiff_t)sizeof(int);

    for (r = 0; r < rows; ++r) {
        int *row_ptr = matrix + r * ld;
        int c = 0;

        if ((r & 1) == 0) {
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t vsrc = __riscv_vle32_v_i32m1(src + k, vl);
                __riscv_vse32_v_i32m1(row_ptr + c, vsrc, vl);
                c += (int)vl;
                k += (int)vl;
            }
        } else {
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t vsrc = __riscv_vle32_v_i32m1(src + k, vl);
                __riscv_vsse32_v_i32m1(row_ptr + (cols - 1 - c), neg_stride, vsrc, vl);
                c += (int)vl;
                k += (int)vl;
            }
        }

        for (c = cols; c < ld;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(ld - c));
            __riscv_vse32_v_i32m1(row_ptr + c, __riscv_vmv_v_x_i32m1(0, vl), vl);
            c += (int)vl;
        }
    }

    for (r = 0; r < rows; ++r) {
        const int *row_ptr = matrix + r * ld;
        int *dst_ptr = out + r * ld;

        if (cols == 1) {
            int sum = row_ptr[0];
            if (r > 0) {
                sum += row_ptr[-ld];
            }
            if (r + 1 < rows) {
                sum += row_ptr[ld];
            }
            dst_ptr[0] = sum;
        } else {
            int last = cols - 1;

            int sum0 = row_ptr[0];
            if (r > 0) {
                sum0 += row_ptr[-ld];
            }
            if (r + 1 < rows) {
                sum0 += row_ptr[ld];
            }
            sum0 += row_ptr[1];
            dst_ptr[0] = sum0;

            int c = 1;
            if (r == 0) {
                while (c < last) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(last - c));
                    vint32m1_t vsum = __riscv_vle32_v_i32m1(row_ptr + c, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(row_ptr + ld + c, vl), vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(row_ptr + c - 1, vl), vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(row_ptr + c + 1, vl), vl);
                    __riscv_vse32_v_i32m1(dst_ptr + c, vsum, vl);
                    c += (int)vl;
                }
            } else if (r + 1 >= rows) {
                while (c < last) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(last - c));
                    vint32m1_t vsum = __riscv_vle32_v_i32m1(row_ptr + c, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(row_ptr - ld + c, vl), vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(row_ptr + c - 1, vl), vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(row_ptr + c + 1, vl), vl);
                    __riscv_vse32_v_i32m1(dst_ptr + c, vsum, vl);
                    c += (int)vl;
                }
            } else {
                while (c < last) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(last - c));
                    vint32m1_t vsum = __riscv_vle32_v_i32m1(row_ptr + c, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(row_ptr - ld + c, vl), vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(row_ptr + ld + c, vl), vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(row_ptr + c - 1, vl), vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, __riscv_vle32_v_i32m1(row_ptr + c + 1, vl), vl);
                    __riscv_vse32_v_i32m1(dst_ptr + c, vsum, vl);
                    c += (int)vl;
                }
            }

            int sumL = row_ptr[last];
            if (r > 0) {
                sumL += row_ptr[-ld + last];
            }
            if (r + 1 < rows) {
                sumL += row_ptr[ld + last];
            }
            sumL += row_ptr[last - 1];
            dst_ptr[last] = sumL;
        }

        for (int c = cols; c < ld;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(ld - c));
            __riscv_vse32_v_i32m1(dst_ptr + c, __riscv_vmv_v_x_i32m1(0, vl), vl);
            c += (int)vl;
        }
    }

    return k;
}
