/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6691
 * Dataset record id: teacher::codenet_27868fd17fb9371a_variant_a::grounded_direct_v1
 * sample_id: codenet_27868fd17fb9371a_variant_a
 * split: val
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
int collect_strided_combination_sums(const int *data, int n, int stride, int pick, int low, int high, int *out, int out_cap)
{
    if (data == 0 || out == 0 || n <= 0 || stride <= 0 || pick <= 0 || pick > n || out_cap <= 0) {
        return 0;
    }

    int idx[pick];
    for (int i = 0; i < pick; ++i) {
        idx[i] = i;
    }

    int written = 0;
    for (;;) {
        int sum = 0;
        for (int j = 0; j < pick; ++j) {
            sum += *(data + idx[j] * stride);
        }

        if (sum >= low && sum <= high) {
            out[written] = sum;
            ++written;
            if (written >= out_cap) {
                break;
            }
        }

        int pos = pick - 1;
        while (pos >= 0 && idx[pos] == n - pick + pos) {
            --pos;
        }
        if (pos < 0) {
            break;
        }

        ++idx[pos];
        for (int j = pos + 1; j < pick; ++j) {
            idx[j] = idx[j - 1] + 1;
        }
    }

    return written;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int collect_strided_combination_sums(const int *data, int n, int stride, int pick, int low, int high, int *out, int out_cap)
{
    if (data == 0 || out == 0 || n <= 0 || stride <= 0 || pick <= 0 || pick > n || out_cap <= 0) {
        return 0;
    }

    int idx[pick];
    for (int i = 0; i < pick; ++i) {
        idx[i] = i;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    int written = 0;

    for (;;) {
        int sum = 0;
        int j = 0;

        while (j < pick) {
            int run = 1;
            while (j + run < pick && idx[j + run] == idx[j] + run) {
                ++run;
            }

            int consumed = 0;
            while (consumed < run) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(run - consumed));
                const int *base = data + (idx[j] + consumed) * stride;
                vint32m1_t vs = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vs, vzero, vl);
                sum += __riscv_vmv_x_s_i32m1_i32(vred);
                consumed += (int)vl;
            }

            j += run;
        }

        if (sum >= low && sum <= high) {
            out[written] = sum;
            ++written;
            if (written >= out_cap) {
                break;
            }
        }

        int pos = pick - 1;
        while (pos >= 0 && idx[pos] == n - pick + pos) {
            --pos;
        }
        if (pos < 0) {
            break;
        }

        ++idx[pos];
        for (int k = pos + 1; k < pick; ++k) {
            idx[k] = idx[k - 1] + 1;
        }
    }

    return written;
}
