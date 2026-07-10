/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7216
 * Dataset record id: teacher::codenet_177ed24ea6cc589c_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_177ed24ea6cc589c_variant_a
 * split: val
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: vec1d_fp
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
double merge_pairwise_clipped_strided(float *x, float *temp, int n, int run, int stride, float cap)
{
    if (x == 0 || temp == 0 || n <= 0 || run <= 0 || stride <= 0) {
        return 0.0;
    }

    int left = 0;
    int k = 0;
    double clipped_sum = 0.0;

    while (left < n) {
        int mid = left + run;
        int right = mid + run;
        if (mid > n) {
            mid = n;
        }
        if (right > n) {
            right = n;
        }

        int i = left;
        int j = mid;

        while (i < mid && j < right) {
            float vi = x[i * stride];
            float vj = x[j * stride];
            float chosen;

            if (vi <= vj) {
                chosen = vi;
                i++;
            } else {
                chosen = vj;
                j++;
            }

            if (chosen > cap) {
                clipped_sum += (double)(chosen - cap);
                chosen = cap;
            } else if (chosen < -cap) {
                clipped_sum += (double)(-cap - chosen);
                chosen = -cap;
            }

            temp[k++] = chosen;
        }

        while (i < mid) {
            float chosen = x[i * stride];
            if (chosen > cap) {
                clipped_sum += (double)(chosen - cap);
                chosen = cap;
            } else if (chosen < -cap) {
                clipped_sum += (double)(-cap - chosen);
                chosen = -cap;
            }
            temp[k++] = chosen;
            i++;
        }

        while (j < right) {
            float chosen = x[j * stride];
            if (chosen > cap) {
                clipped_sum += (double)(chosen - cap);
                chosen = cap;
            } else if (chosen < -cap) {
                clipped_sum += (double)(-cap - chosen);
                chosen = -cap;
            }
            temp[k++] = chosen;
            j++;
        }

        left = right;
    }

    for (int t = 0; t < k; ++t) {
        x[t * stride] = temp[t];
    }

    return clipped_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double merge_pairwise_clipped_strided(float *x, float *temp, int n, int run, int stride, float cap)
{
    if (x == 0 || temp == 0 || n <= 0 || run <= 0 || stride <= 0) {
        return 0.0;
    }

    const float negcap = -cap;

    int left = 0;
    int k = 0;
    double clipped_sum = 0.0;

    while (left < n) {
        int mid = left + run;
        int right = mid + run;
        if (mid > n) {
            mid = n;
        }
        if (right > n) {
            right = n;
        }

        int i = left;
        int j = mid;

        while (i < mid && j < right) {
            float vi = x[i * stride];
            float vj = x[j * stride];
            float chosen;

            if (vi <= vj) {
                chosen = vi;
                i++;
            } else {
                chosen = vj;
                j++;
            }

            if (chosen > cap) {
                clipped_sum += (double)(chosen - cap);
                chosen = cap;
            } else if (chosen < negcap) {
                clipped_sum += (double)(negcap - chosen);
                chosen = negcap;
            }

            temp[k++] = chosen;
        }

        while (i < mid) {
            float chosen = x[i * stride];
            if (chosen > cap) {
                clipped_sum += (double)(chosen - cap);
                chosen = cap;
            } else if (chosen < negcap) {
                clipped_sum += (double)(negcap - chosen);
                chosen = negcap;
            }
            temp[k++] = chosen;
            i++;
        }

        while (j < right) {
            float chosen = x[j * stride];
            if (chosen > cap) {
                clipped_sum += (double)(chosen - cap);
                chosen = cap;
            } else if (chosen < negcap) {
                clipped_sum += (double)(negcap - chosen);
                chosen = negcap;
            }
            temp[k++] = chosen;
            j++;
        }

        left = right;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(float);
    for (int t = 0; t < k; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(k - t));
        vfloat32m1_t v = __riscv_vle32_v_f32m1(temp + t, vl);
        __riscv_vsse32_v_f32m1(x + (ptrdiff_t)t * (ptrdiff_t)stride, byte_stride, v, vl);
        t += (int)vl;
    }

    return clipped_sum;
}
