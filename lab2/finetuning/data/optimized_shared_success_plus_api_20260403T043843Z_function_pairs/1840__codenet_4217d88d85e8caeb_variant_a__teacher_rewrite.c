/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1840
 * Dataset record id: teacher::codenet_4217d88d85e8caeb_variant_a::grounded_direct_v1
 * sample_id: codenet_4217d88d85e8caeb_variant_a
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
int count_strided_quadruple_matches(const int *arr, int n, int stride, int target, int *bins, int bin_count) {
    if (arr == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int total = 0;
    for (int i = 0; i < n; i += stride) {
        const int *pi = arr + i;
        for (int j = i + stride; j < n; j += stride) {
            const int *pj = arr + j;
            int pair_sum = *pi + *pj;
            for (int m = j + stride; m < n; m += stride) {
                const int *pm = arr + m;
                int triple_sum = pair_sum + *pm;
                for (int t = m + stride; t < n; t += stride) {
                    int sum = triple_sum + *(arr + t);
                    if (sum == target) {
                        total++;
                        if (bins != 0 && bin_count > 0) {
                            int key = (*pi - *pj + *pm - *(arr + t)) % bin_count;
                            if (key < 0) {
                                key += bin_count;
                            }
                            bins[key] += 1;
                        }
                    }
                }
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_quadruple_matches(const int *arr, int n, int stride, int target, int *bins, int bin_count)
{
    if (arr == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int total = 0;

    if (bins == 0 || bin_count <= 0) {
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

        for (int i = 0; i < n; i += stride) {
            int vi = arr[i];
            for (int j = i + stride; j < n; j += stride) {
                int vj = arr[j];
                int pair_sum = vi + vj;
                for (int m = j + stride; m < n; m += stride) {
                    int vm = arr[m];
                    int triple_sum = pair_sum + vm;
                    int t_start = m + stride;
                    if (t_start >= n) {
                        continue;
                    }

                    int count = ((n - 1) - t_start) / stride + 1;
                    if (count <= 0) {
                        continue;
                    }

                    size_t vl = __riscv_vsetvl_e32m1((size_t)count);
                    int vec_w = (int)vl;
                    if (vec_w <= 0) {
                        vec_w = 1;
                    }
                    int vec_end = count - (count % vec_w);

                    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                    vint32m1_t vcount = vzero;

                    const int *base = arr + t_start;
                    for (int processed = 0; processed < vec_end; processed += vec_w) {
                        vint32m1_t vt =
                            __riscv_vlse32_v_i32m1((const int32_t *)base, byte_stride, vl);
                        vint32m1_t vsum = __riscv_vadd_vx_i32m1(vt, triple_sum, vl);
                        vbool32_t match = __riscv_vmseq_vx_i32m1_b32(vsum, target, vl);
                        vcount = __riscv_vadd_vx_i32m1_m(match, vcount, 1, vl);
                        base += (ptrdiff_t)vec_w * (ptrdiff_t)stride;
                    }

                    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vcount, vzero, vl);
                    int32_t partial = 0;
                    __riscv_vse32_v_i32m1(&partial, red, __riscv_vsetvl_e32m1(1));
                    total += (int)partial;

                    for (int rem = vec_end; rem < count; ++rem) {
                        if (triple_sum + *base == target) {
                            total++;
                        }
                        base += stride;
                    }
                }
            }
        }
        return total;
    }

    for (int i = 0; i < n; i += stride) {
        int vi = arr[i];
        for (int j = i + stride; j < n; j += stride) {
            int vj = arr[j];
            int pair_sum = vi + vj;
            for (int m = j + stride; m < n; m += stride) {
                int vm = arr[m];
                int triple_sum = pair_sum + vm;
                for (int t = m + stride; t < n; t += stride) {
                    int vt = arr[t];
                    int sum = triple_sum + vt;
                    if (sum == target) {
                        total++;
                        int key = (vi - vj + vm - vt) % bin_count;
                        if (key < 0) {
                            key += bin_count;
                        }
                        bins[key] += 1;
                    }
                }
            }
        }
    }

    return total;
}
