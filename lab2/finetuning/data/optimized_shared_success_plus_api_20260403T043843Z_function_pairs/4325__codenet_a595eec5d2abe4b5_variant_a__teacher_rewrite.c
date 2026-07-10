/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4325
 * Dataset record id: teacher::codenet_a595eec5d2abe4b5_variant_a::grounded_direct_v1
 * sample_id: codenet_a595eec5d2abe4b5_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
int update_stride_reduce(int *a, int n, int threshold, int *total_after) {
    int i = 0;
    int j = n;
    int updates = 0;
    int total = 0;

    while (i < j) {
        if (a[i] <= threshold) {
            total += a[i];
            i++;
            continue;
        }

        int k = 1;
        while (i + k < j && (k + a[i + k - 1]) < (j - i)) {
            int *dst = a + i + k;
            int src = *(a + i + k - 1);
            if (src > *dst) {
                *dst = src - threshold;
                updates++;
            } else {
                *dst = src;
            }
            total += *dst;
            k++;
        }

        i += k;
        j -= k;
    }

    while (i < n) {
        total += a[i];
        i++;
    }

    if (total_after != 0) {
        *total_after = total;
    }
    return updates;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int update_stride_reduce(int *a, int n, int threshold, int *total_after)
{
    int i = 0;
    int j = n;
    int updates = 0;
    int total_scalar = 0;

    size_t vl = 0;
    vint32m1_t vacc;
    if (n > 0) {
        vl = __riscv_vsetvl_e32m1((size_t)n);
        vacc = __riscv_vmv_v_x_i32m1(0, vl);
    }

    while (i < j) {
        if (a[i] <= threshold) {
            int start = i;
            int r = i;
            while (r < j && a[r] <= threshold) {
                r++;
            }

            int len = r - start;
            if (vl != 0) {
                int off = 0;
                for (; off + (int)vl <= len; off += (int)vl) {
                    vint32m1_t v =
                        __riscv_vle32_v_i32m1((const int32_t *)(a + start + off), vl);
                    vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
                }
                for (; off < len; ++off) {
                    total_scalar += a[start + off];
                }
            } else {
                for (int off = 0; off < len; ++off) {
                    total_scalar += a[start + off];
                }
            }

            i = r;
            continue;
        }

        int k = 1;
        while (i + k < j && (k + a[i + k - 1]) < (j - i)) {
            int *dst = a + i + k;
            int src = a[i + k - 1];
            if (src > *dst) {
                *dst = src - threshold;
                updates++;
            } else {
                *dst = src;
            }
            total_scalar += *dst;
            k++;
        }

        i += k;
        j -= k;
    }

    if (i < n) {
        int len = n - i;
        if (vl != 0) {
            int off = 0;
            for (; off + (int)vl <= len; off += (int)vl) {
                vint32m1_t v =
                    __riscv_vle32_v_i32m1((const int32_t *)(a + i + off), vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, v, vl);
            }
            for (; off < len; ++off) {
                total_scalar += a[i + off];
            }
        } else {
            for (int off = 0; off < len; ++off) {
                total_scalar += a[i + off];
            }
        }
    }

    int total = total_scalar;
    if (vl != 0) {
        vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, z, vl);
        int32_t partial = 0;
        __riscv_vse32_v_i32m1(&partial, red, 1);
        total += (int)partial;
    }

    if (total_after != 0) {
        *total_after = total;
    }
    return updates;
}
