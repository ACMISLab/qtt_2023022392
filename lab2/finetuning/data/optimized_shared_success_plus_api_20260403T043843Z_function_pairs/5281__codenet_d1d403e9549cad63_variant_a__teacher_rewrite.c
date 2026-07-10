/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5281
 * Dataset record id: teacher::codenet_d1d403e9549cad63_variant_a::grounded_direct_v1
 * sample_id: codenet_d1d403e9549cad63_variant_a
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
int accumulate_stride_profile(const int *input, int n, int *flags, int *prefix_sum) {
    if (!input || !flags || !prefix_sum || n <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        flags[i] = 0;
        prefix_sum[i] = 0;
    }

    for (int i = 1; i < n; ++i) {
        int stride = (input[i - 1] & 3) + 1;
        if ((i & 1) == 0) {
            stride += 1;
        }
        for (int j = i; j < n; j += stride) {
            flags[j] += 1;
            if (input[j] < input[i - 1]) {
                flags[j] += 1;
            }
        }
    }

    int running = 0;
    for (int i = 0; i < n; ++i) {
        int odd = (flags[i] ^ (int)((unsigned int)input[i] & 1U)) & 1;
        if (odd) {
            running += input[i];
        } else {
            running -= input[i] / 2;
        }

        if (i > 0 && flags[i] < flags[i - 1]) {
            flags[i] = flags[i - 1];
        }
        prefix_sum[i] = running;
    }

    return running;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int accumulate_stride_profile(const int *input, int n, int *flags, int *prefix_sum)
{
    if (!input || !flags || !prefix_sum || n <= 0) {
        return 0;
    }

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(flags + i, vzero, vl);
        __riscv_vse32_v_i32m1(prefix_sum + i, vzero, vl);
        i += (int)vl;
    }

    for (i = 1; i < n; ++i) {
        int prev = input[i - 1];
        int stride = (prev & 3) + 1;
        if ((i & 1) == 0) {
            stride += 1;
        }

        ptrdiff_t stride_bytes = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
        int j = i;
        while (j < n) {
            int count = (n - j + stride - 1) / stride;
            while (count > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)count);

                vint32m1_t v_flags = __riscv_vlse32_v_i32m1((const int32_t *)(flags + j), stride_bytes, vl);
                vint32m1_t v_in = __riscv_vlse32_v_i32m1((const int32_t *)(input + j), stride_bytes, vl);

                vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(v_in, prev, vl);

                vint32m1_t v_new = __riscv_vadd_vx_i32m1(v_flags, 1, vl);
                v_new = __riscv_vadd_vx_i32m1_m(m_lt, v_new, 1, vl);

                __riscv_vsse32_v_i32m1((int32_t *)(flags + j), stride_bytes, v_new, vl);

                j += (int)vl * stride;
                count -= (int)vl;
            }
        }
    }

    int running = 0;
    for (i = 0; i < n; ++i) {
        int odd = (flags[i] ^ (int)((unsigned int)input[i] & 1U)) & 1;
        if (odd) {
            running += input[i];
        } else {
            running -= input[i] / 2;
        }

        if (i > 0 && flags[i] < flags[i - 1]) {
            flags[i] = flags[i - 1];
        }
        prefix_sum[i] = running;
    }

    return running;
}
