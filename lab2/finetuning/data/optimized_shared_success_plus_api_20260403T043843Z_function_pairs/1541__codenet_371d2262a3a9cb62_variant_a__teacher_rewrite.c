/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1541
 * Dataset record id: teacher::codenet_371d2262a3a9cb62_variant_a::grounded_direct_v1
 * sample_id: codenet_371d2262a3a9cb62_variant_a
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
long long build_stride_conditional_prefix(const int *input, int n, int stride, int *output) {
    if (input == 0 || output == 0 || n <= 0) return 0;
    if (stride <= 0) stride = 1;

    long long total = 0;
    for (int i = 0; i < n; ++i) {
        int sum = 1;
        for (int j = 0; j <= 9; ++j) {
            int idx = i - j * stride;
            if (idx < 0) break;

            int v = *(input + idx);
            if ((v & 1) == 0) {
                sum += v;
            } else {
                sum += v - j;
            }
        }

        if (sum < 0) {
            sum = -sum;
        } else if (i > 0 && output[i - 1] > sum) {
            sum += output[i - 1] - sum;
        }

        *(output + i) = sum;
        total += sum;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long build_stride_conditional_prefix(const int *input, int n, int stride, int *output)
{
    if (input == 0 || output == 0 || n <= 0) return 0;
    if (stride <= 0) stride = 1;

    long long total = 0;

    long long start_ll = (long long)stride * 9LL;
    int start = (start_ll > (long long)n) ? n : (int)start_ll;

    for (int i = 0; i < start; ++i) {
        int sum = 1;
        for (int j = 0; j <= 9; ++j) {
            int idx = i - j * stride;
            if (idx < 0) break;
            int v = input[idx];
            if ((v & 1) == 0) sum += v;
            else sum += v - j;
        }

        if (sum < 0) {
            sum = -sum;
        } else if (i > 0 && output[i - 1] > sum) {
            sum += output[i - 1] - sum;
        }

        output[i] = sum;
        total += (long long)sum;
    }

    if (start < n) {
        const int32_t jvals[10] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
        ptrdiff_t byte_stride = -(ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

        for (int i = start; i < n; ++i) {
            int sum = 1;
            int j0 = 0;

            while (j0 < 10) {
                size_t vl = __riscv_vsetvl_e32m8((size_t)(10 - j0));
                const int32_t *base = (const int32_t *)(input + (i - j0 * stride));

                vint32m8_t v = __riscv_vlse32_v_i32m8(base, byte_stride, vl);
                vint32m8_t vj = __riscv_vle32_v_i32m8(jvals + j0, vl);
                vint32m8_t vodd = __riscv_vand_vx_i32m8(v, 1, vl);
                vint32m8_t vpen = __riscv_vmul_vv_i32m8(vodd, vj, vl);
                vint32m8_t vadj = __riscv_vsub_vv_i32m8(v, vpen, vl);

                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, 1);
                vint32m1_t vred = __riscv_vredsum_vs_i32m8_i32m1(vadj, vzero, vl);

                size_t vl1 = __riscv_vsetvl_e32m1(1);
                int32_t part = 0;
                __riscv_vse32_v_i32m1(&part, vred, vl1);

                sum += (int)part;
                j0 += (int)vl;
            }

            if (sum < 0) {
                sum = -sum;
            } else if (i > 0 && output[i - 1] > sum) {
                sum = output[i - 1];
            }

            output[i] = sum;
            total += (long long)sum;
        }
    }

    return total;
}
