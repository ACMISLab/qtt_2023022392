/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2105
 * Dataset record id: teacher::codenet_4bc671d33fb80dff_variant_a::grounded_direct_v1
 * sample_id: codenet_4bc671d33fb80dff_variant_a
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
int bounded_stride_accumulate(const int *a, int n, int stride, int budget, int *prefix_buf, int prefix_cap) {
    int sum = 0;
    int partial = 0;
    int chosen = 0;
    int prev = 0;

    if (stride <= 0) {
        stride = 1;
    }

    for (int p = 0; p < n; p += stride) {
        int v = a[p];
        if (v >= 0) {
            partial += v;
            if (chosen < prefix_cap) {
                prefix_buf[chosen] = partial;
            }
            chosen++;
            prev = v % 10;
            if (partial <= budget) {
                sum += v;
            } else {
                sum -= (partial - budget);
            }
        } else if (chosen < n) {
            for (int i = prev + 1; i < 10; ++i) {
                if (partial + i <= budget) {
                    int q = p + i * stride;
                    if (q < n) {
                        int cand = a[q];
                        if (cand > i) {
                            sum += cand - i;
                        } else {
                            sum++;
                        }
                    }
                }
            }
        }
    }

    int reduction = 0;
    int limit = chosen < prefix_cap ? chosen : prefix_cap;
    for (int k = 0; k < limit; ++k) {
        reduction += (prefix_buf[k] < budget) ? prefix_buf[k] : budget;
    }

    return sum + reduction;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int bounded_stride_accumulate(const int *a, int n, int stride, int budget, int *prefix_buf, int prefix_cap)
{
    int sum = 0;
    int partial = 0;
    int chosen = 0;
    int prev = 0;

    if (stride <= 0) {
        stride = 1;
    }

    for (int p = 0; p < n; p += stride) {
        int v = a[p];
        if (v >= 0) {
            partial += v;
            if (chosen < prefix_cap) {
                prefix_buf[chosen] = partial;
            }
            chosen++;
            prev = v % 10;
            if (partial <= budget) {
                sum += v;
            } else {
                sum -= (partial - budget);
            }
        } else if (chosen < n) {
            for (int i = prev + 1; i < 10; ++i) {
                if (partial + i <= budget) {
                    int q = p + i * stride;
                    if (q < n) {
                        int cand = a[q];
                        if (cand > i) {
                            sum += cand - i;
                        } else {
                            sum++;
                        }
                    }
                }
            }
        }
    }

    int reduction = 0;
    int limit = chosen < prefix_cap ? chosen : prefix_cap;
    if (limit > 0) {
        const size_t ulimit = (size_t)limit;
        const size_t vlmax = __riscv_vsetvl_e32m1(ulimit);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        size_t k = 0;
        for (; k + vlmax <= ulimit; k += vlmax) {
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(prefix_buf + k), vlmax);
            vint32m1_t vmin = __riscv_vmin_vx_i32m1(v, budget, vlmax);
            vacc = __riscv_vadd_vv_i32m1(vacc, vmin, vlmax);
        }
        if (k < ulimit) {
            const size_t vl = __riscv_vsetvl_e32m1(ulimit - k);
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(prefix_buf + k), vl);
            vint32m1_t vmin = __riscv_vmin_vx_i32m1(v, budget, vl);
            vacc = __riscv_vadd_vv_i32m1(vacc, vmin, vl);
        }

        reduction = __riscv_vmv_x_s_i32m1_i32(
            __riscv_vredsum_vs_i32m1_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax));
    }

    return sum + reduction;
}
